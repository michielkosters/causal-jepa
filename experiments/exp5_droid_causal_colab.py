"""
Experiment 5 — Real-World DROID-100 (224x224 RGB, 98 Real Franka Panda Robot Labs)
Colab GPU Benchmark (`colab run --gpu L4 --timeout 0`):
  - Official `lerobot/droid_100` exterior camera video @ 224x224 + Frozen DINOv2-Small
  - 75% / 25% camera-consistent temporal split per episode, 3 seeds
  - Compares 4 matched-capacity world models:
      1. LeWM (SIGReg, Residual Belief)
      2. A^2-JEPA Offline (LeWM + 30*IDM, Residual Belief)
      3. ACE-JEPA (Memoryless)
      4. Causal-JEPA (BACE Residual Belief + Cross-Fitted DML Shrinkage)
  - Evaluates:
      * Clean 7-DoF Real-Robot Arm Pose R^2
      * 3-Frame Visual Blackout Occluded Tracking R^2
      * 3-Step Open-Loop Latent Rollout Pose MSE
"""
import json
import os
import subprocess
import sys
import time

def ensure_deps():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "timm", "opencv-python-headless", "pyarrow", "huggingface_hub"],
        check=True,
    )
    if not os.path.exists("causal-jepa"):
        subprocess.run(["git", "clone", "-q", "https://github.com/michielkosters/causal-jepa.git"], check=True)
    sys.path.insert(0, os.path.abspath("causal-jepa"))


ensure_deps()

import cv2
import numpy as np
import pyarrow.parquet as pq
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from causal_jepa import causal_jepa_loss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)


def load_droid_features(max_episodes=100, stride=5, img_size=224):
    repo_id = "lerobot/droid_100"
    print(f"Downloading {repo_id} parquet + exterior MP4...", flush=True)
    pq_path = hf_hub_download(repo_id=repo_id, filename="data/chunk-000/file-000.parquet", repo_type="dataset")
    mp4_path = hf_hub_download(
        repo_id=repo_id,
        filename="videos/observation.images.exterior_image_1_left/chunk-000/file-000.mp4",
        repo_type="dataset",
    )
    tbl = pq.read_table(pq_path)
    ep_ids = tbl["episode_index"].to_numpy()
    frame_ids = tbl["frame_index"].to_numpy()
    states_col = tbl["observation.state"].to_pylist()
    actions_col = tbl["action"].to_pylist()
    n_total = len(ep_ids)

    cap = cv2.VideoCapture(mp4_path)
    episodes = {}
    for row_idx in range(n_total):
        ok, bgr = cap.read()
        if not ok:
            break
        ep = int(ep_ids[row_idx])
        fi = int(frame_ids[row_idx])
        if ep < max_episodes and (fi % stride == 0):
            rgb = cv2.cvtColor(cv2.resize(bgr, (img_size, img_size)), cv2.COLOR_BGR2RGB)
            buf = episodes.setdefault(ep, {"imgs": [], "states": [], "actions": []})
            buf["imgs"].append(rgb)
            buf["states"].append(np.asarray(states_col[row_idx], dtype=np.float32).ravel()[:7])
            buf["actions"].append(np.asarray(actions_col[row_idx], dtype=np.float32).ravel()[:7])
        if ep >= max_episodes:
            break
    cap.release()

    dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(DEVICE).eval()
    for p in dino.parameters():
        p.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_u8(arr_u8):
        out = []
        for i in range(0, len(arr_u8), 64):
            x = torch.from_numpy(arr_u8[i : i + 64]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            out.append(dino(x).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    # Zero-frame embedding for 3-frame visual blackout
    black_feat = encode_u8(np.zeros((1, img_size, img_size, 3), dtype=np.uint8))[0]

    ep_list = []
    for ep in sorted(episodes.keys()):
        b = episodes[ep]
        if len(b["imgs"]) >= 16:
            imgs = np.stack(b["imgs"], axis=0)
            feats = encode_u8(imgs)
            states = np.stack(b["states"], axis=0)
            acts = np.stack(b["actions"], axis=0)
            # Action deltas: use delta state if action is absolute or normalized action directly
            ep_list.append({"ep_id": ep, "feat": feats, "state": states, "act": acts})
    print(f"Loaded {len(ep_list)} real-world DROID episodes ({sum(len(e['feat']) for e in ep_list)} frames @ 224x224 DINOv2).", flush=True)
    return ep_list, black_feat


def build_windows(ep_list, black_feat, L=10, blackout_p=0.25, seed=0):
    rng = np.random.RandomState(seed)
    tr_x, tr_a, tr_s = [], [], []
    te_x, te_x_blk, te_a, te_s = [], [], [], []
    for e in ep_list:
        F_e, A_e, S_e = e["feat"], e["act"], e["state"]
        T = len(F_e)
        sp = int(0.75 * T)
        for t in range(0, sp - L):
            x_w = F_e[t : t + L].copy()
            # During training, simulate occasional 1-3 frame occlusions in history so belief learns tracking
            if rng.rand() < blackout_p:
                k_blk = rng.randint(1, 4)
                st = rng.randint(2, L - 3 - k_blk)
                x_w[st : st + k_blk] = black_feat
            tr_x.append(x_w)
            tr_a.append(A_e[t : t + L - 1])
            tr_s.append(S_e[t : t + L])
        for t in range(sp, T - L):
            x_w = F_e[t : t + L].copy()
            x_b = x_w.copy()
            # 3-frame visual blackout right before t_anchor (frames 3, 4, 5 when t_anchor=5)
            x_b[3:6] = black_feat
            te_x.append(x_w)
            te_x_blk.append(x_b)
            te_a.append(A_e[t : t + L - 1])
            te_s.append(S_e[t : t + L])
    return (
        np.asarray(tr_x, np.float32), np.asarray(tr_a, np.float32), np.asarray(tr_s, np.float32),
        np.asarray(te_x, np.float32), np.asarray(te_x_blk, np.float32), np.asarray(te_a, np.float32), np.asarray(te_s, np.float32),
    )


def fit_dml_propensity(X_tr, A_tr, t_anchor=5, n_folds=4, epochs=250):
    x0 = torch.tensor(X_tr[:, t_anchor], device=DEVICE)
    a0 = torch.tensor(A_tr[:, t_anchor], device=DEVICE)
    D, Da = x0.shape[1], a0.shape[1]
    mu_oof, std_oof = torch.zeros_like(a0), torch.ones_like(a0)
    folds = torch.chunk(torch.randperm(len(x0), device=DEVICE), n_folds)
    for k in range(n_folds):
        va, tr = folds[k], torch.cat([folds[j] for j in range(n_folds) if j != k])
        net = nn.Sequential(nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * Da)).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            bi = tr[torch.randint(0, len(tr), (128,), device=DEVICE)]
            o = net(x0[bi])
            mu, ls = o[:, :Da], o[:, Da:].clamp(-2.5, 1.0)
            loss = (0.5 * ((a0[bi] - mu) / torch.exp(ls)).pow(2) + ls).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ov = net(x0[va])
            mu_oof[va] = ov[:, :Da]
            std_oof[va] = torch.exp(ov[:, Da:].clamp(-2.5, 1.0))
    r2 = 1.0 - (a0 - mu_oof).pow(2).sum().item() / ((a0 - a0.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
    alpha = max(0.0, min(1.0, r2))
    return mu_oof, std_oof, r2, alpha


class ObsEnc(nn.Module):
    def __init__(self, d_in=384, d_y=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, d_y))

    def forward(self, x):
        return self.net(x)


class ResBelief(nn.Module):
    def __init__(self, d_y=48, d_a=7, d_m=48):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_m, batch_first=True)

    def forward(self, y_hist, a_hist):
        B, L, _ = y_hist.shape
        ap = torch.zeros(B, L, a_hist.shape[-1], device=y_hist.device, dtype=y_hist.dtype)
        if L > 1:
            ap[:, 1:] = a_hist[:, : L - 1]
        m, _ = self.gru(torch.cat([y_hist, ap], -1))
        return torch.cat([y_hist[:, -1], m[:, -1]], -1)


class DynPred(nn.Module):
    def __init__(self, d_b, d_a=7):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_b + d_a, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, d_b))

    def forward(self, b, a):
        return b + self.net(torch.cat([b, a], -1))


def ridge_probe(Z_tr, Y_tr, Z_te, Y_te):
    mu = Z_tr.mean(0, keepdims=True)
    sd = Z_tr.std(0, keepdims=True) + 1e-6
    Zt, Ze = (Z_tr - mu) / sd, (Z_te - mu) / sd
    n_sp = max(1, int(0.8 * len(Zt)))
    Xa1 = np.concatenate([Zt[:n_sp], np.ones((n_sp, 1), np.float32)], axis=1)
    best_lam, best_mse = 1.0, 1e18
    for lam in (0.1, 1.0, 10.0, 100.0):
        I = np.eye(Xa1.shape[1], dtype=np.float32)
        I[-1, -1] = 0.0
        W_try = np.linalg.solve(Xa1.T @ Xa1 + lam * I, Xa1.T @ Y_tr[:n_sp])
        mse_try = float(np.mean((Y_tr[n_sp:] - (Zt[n_sp:] @ W_try[:-1] + W_try[-1])) ** 2))
        if mse_try < best_mse:
            best_mse, best_lam = mse_try, lam
    X1 = np.concatenate([Zt, np.ones((len(Zt), 1), np.float32)], axis=1)
    I = np.eye(X1.shape[1], dtype=np.float32)
    I[-1, -1] = 0.0
    W = np.linalg.solve(X1.T @ X1 + best_lam * I, X1.T @ Y_tr)
    pred = Ze @ W[:-1] + W[-1]
    r2 = 1.0 - float(np.sum((Y_te - pred) ** 2)) / (float(np.sum((Y_te - Y_te.mean(0, keepdims=True)) ** 2)) + 1e-8)
    return r2, W[:-1], W[-1], mu, sd


def main():
    t0 = time.time()
    ep_list, black_feat = load_droid_features(max_episodes=100, stride=5, img_size=224)
    L, t_anc, H = 10, 5, 3
    X_tr, A_tr, S_tr, X_te, X_te_blk, A_te, S_te = build_windows(ep_list, black_feat, L=L, blackout_p=0.25, seed=42)
    print(f"Windows: train={len(X_tr)}, test={len(X_te)} (L={L}, t_anc={t_anc}, H={H})", flush=True)

    # Normalize actions for stable training
    a_mu = A_tr.reshape(-1, 7).mean(0, keepdims=True)
    a_sd = A_tr.reshape(-1, 7).std(0, keepdims=True) + 1e-6
    A_tr_n = (A_tr - a_mu) / a_sd
    A_te_n = (A_te - a_mu) / a_sd

    mu_oof, std_oof, r2_oof, alpha = fit_dml_propensity(X_tr, A_tr_n, t_anchor=t_anc)
    print(f"DROID Cross-Fitted DML Propensity R^2_OOF = {r2_oof:.3f} -> alpha_dml = {alpha:.3f}", flush=True)

    X_tr_t, A_tr_t = torch.tensor(X_tr, device=DEVICE), torch.tensor(A_tr_n, device=DEVICE)
    X_te_t, X_te_blk_t, A_te_t = torch.tensor(X_te, device=DEVICE), torch.tensor(X_te_blk, device=DEVICE), torch.tensor(A_te_n, device=DEVICE)

    models = [
        "LeWM (SIGReg, Belief)",
        "A2-JEPA Offline (LeWM+30*IDM, Belief)",
        "ACE-JEPA (Memoryless)",
        "Causal-JEPA (BACE + DML Shrinkage)",
    ]
    res = {m: [] for m in models}
    steps, seeds = 1500, 3
    d_y, d_m = 48, 48

    for seed in range(seeds):
        for mname in models:
            torch.manual_seed(seed)
            np.random.seed(seed)
            use_belief = "Memoryless" not in mname
            d_b = (d_y + d_m) if use_belief else d_y
            enc = ObsEnc(384, d_y).to(DEVICE)
            bel = ResBelief(d_y, 7, d_m).to(DEVICE) if use_belief else None
            pred = DynPred(d_b, 7).to(DEVICE)
            readout = nn.Linear(d_b, d_y).to(DEVICE) if use_belief else (lambda b: b)
            idm = nn.Sequential(nn.Linear(2 * d_b, 128), nn.SiLU(), nn.Linear(128, 7)).to(DEVICE) if "IDM" in mname else None

            params = list(enc.parameters()) + list(pred.parameters())
            if bel is not None:
                params += list(bel.parameters()) + list(readout.parameters())
            if idm is not None:
                params += list(idm.parameters())
            opt = torch.optim.Adam(params, lr=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

            for _ in range(steps):
                bi = torch.randint(0, len(X_tr_t), (64,), device=DEVICE)
                xb, ab = X_tr_t[bi], A_tr_t[bi]
                if "LeWM" in mname or "IDM" in mname:
                    y_all = enc(xb.flatten(0, 1)).reshape(64, L, d_y)
                    b_anc = bel(y_all[:, : t_anc + 1], ab[:, :t_anc])
                    br, lp = b_anc, 0.0
                    b_seq = [b_anc]
                    for k in range(H):
                        br = pred(br, ab[:, t_anc + k])
                        b_seq.append(br)
                        y_hat = readout(br)
                        lp = lp + (y_hat - y_all[:, t_anc + 1 + k]).pow(2).sum(-1).mean() / H
                    zf = y_all.reshape(-1, d_y)
                    zc = zf - zf.mean(0, keepdim=True)
                    cov = (zc.T @ zc) / (len(zf) - 1)
                    loss = lp + 0.5 * (zf.mean(0).pow(2).mean() + (cov - torch.eye(d_y, device=DEVICE)).pow(2).mean())
                    if idm is not None:
                        b_stack = torch.stack(b_seq, dim=1)
                        loss = loss + 30.0 * F.mse_loss(idm(torch.cat([b_stack[:, :-1], b_stack[:, 1:]], -1)), ab[:, t_anc : t_anc + H])
                else:
                    use_dml = "Causal" in mname
                    loss, _ = causal_jepa_loss(
                        enc, bel, pred, readout,
                        xb[:, : t_anc + 1 + H] if use_belief else xb[:, t_anc : t_anc + 1 + H],
                        ab[:, : t_anc + H] if use_belief else ab[:, t_anc : t_anc + H],
                        t_anchor=t_anc if use_belief else 0,
                        n_neg=31, sigma_y=0.06, sigma_b=0.04, tau=0.25, lam_anc=0.10, beta_y=0.008, lag=0,
                        mu_oof=mu_oof[bi] if use_dml else None,
                        std_oof=std_oof[bi] if use_dml else None,
                        alpha_dml=alpha if use_dml else 0.0,
                    )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
                sched.step()

            enc.eval()
            pred.eval()
            if bel is not None:
                bel.eval()
            with torch.no_grad():
                def get_repr(X_in, A_in):
                    y = enc(X_in.flatten(0, 1)).reshape(len(X_in), L, d_y)
                    if use_belief:
                        return bel(y[:, : t_anc + 1], A_in[:, :t_anc])
                    return y[:, t_anc]

                Z_tr_r = get_repr(X_tr_t, A_tr_t).cpu().numpy()
                Z_te_clean = get_repr(X_te_t, A_te_t)
                Z_te_blk = get_repr(X_te_blk_t, A_te_t)

                # Fit probe on training representations (world model 100% frozen!)
                r2_clean, Wp, bp, zmu, zsd = ridge_probe(Z_tr_r, S_tr[:, t_anc], Z_te_clean.cpu().numpy(), S_te[:, t_anc])
                pred_blk = ((Z_te_blk.cpu().numpy() - zmu) / zsd) @ Wp + bp
                r2_blk = 1.0 - float(np.sum((S_te[:, t_anc] - pred_blk) ** 2)) / (float(np.sum((S_te[:, t_anc] - S_te[:, t_anc].mean(0, keepdims=True)) ** 2)) + 1e-8)

                # 3-step open-loop rollout MSE from clean t_anc
                br = Z_te_clean
                for k in range(3):
                    br = pred(br, A_te_t[:, t_anc + k])
                pred_h3 = ((br.cpu().numpy() - zmu) / zsd) @ Wp + bp
                roll_mse = float(np.mean((pred_h3 - S_te[:, t_anc + 3]) ** 2))

            row = {"r2_clean": round(r2_clean, 3), "r2_blackout": round(r2_blk, 3), "roll_h3_mse": round(roll_mse, 5)}
            res[mname].append(row)
            print(f"  [seed {seed}] {mname:38s} | CleanR2={row['r2_clean']:.3f} | BlackoutR2={row['r2_blackout']:.3f} | Roll3MSE={row['roll_h3_mse']:.5f}", flush=True)

    summary = {
        m: {k: [round(float(np.mean([r[k] for r in rows])), 4), round(float(np.std([r[k] for r in rows])), 4)] for k in rows[0]}
        for m, rows in res.items()
    }
    out = {"r2_oof": round(r2_oof, 3), "alpha_dml": round(alpha, 3), "n_episodes": len(ep_list), "summary": summary, "rows": res, "elapsed_sec": round(time.time() - t0, 1)}
    print("\n=== JSON_START ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    print("=== JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
