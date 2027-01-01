"""
Experiment 4B — Scaled Official Meta-World v3 + Frozen DINOv2-Small (224x224 RGB)
Designed for Google Colab GPU (`colab run --gpu ...`):
  - Tasks: window-open-v3, drawer-open-v3, push-v3 (Official Meta-World v3)
  - 150 fixed-offline expert episodes + 40 OOD interventional episodes per task
  - Frozen DINOv2-Small (vit_small_patch14_dinov2.lvd142m, 224x224 RGB)
  - 1,500 training steps x 3 seeds comparing:
      1. LeWM (SIGReg)
      2. A^2-JEPA Offline (LeWM + 30 * IDM)
      3. ACE-JEPA (Marginal)
      4. Causal-JEPA (Cross-Fitted DML Backdoor, alpha = clip(R^2_OOF, 0, 1))
"""

import json
import os
import subprocess
import sys
import time

os.environ["MUJOCO_GL"] = "egl"

# Ensure dependencies + causal-jepa are installed on the Colab VM
def ensure_deps():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "metaworld", "gymnasium", "mujoco", "timm", "opencv-python-headless"],
        check=True,
    )
    if not os.path.exists("causal-jepa"):
        subprocess.run(["git", "clone", "-q", "https://github.com/michielkosters/causal-jepa.git"], check=True)
    sys.path.insert(0, os.path.abspath("causal-jepa"))


ensure_deps()

import cv2
import gymnasium as gym
import metaworld
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from metaworld.policies import SawyerDrawerOpenV3Policy, SawyerPushV3Policy, SawyerWindowOpenV3Policy
from causal_jepa import causal_jepa_loss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)

IMG_SZ = 224
ACT_DIM = 4
D_Z = 64

dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(DEVICE).eval()
for p in dino.parameters():
    p.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


@torch.no_grad()
def extract_dino_features(frames_uint8, batch_size=64):
    out = []
    for i in range(0, len(frames_uint8), batch_size):
        x = torch.from_numpy(frames_uint8[i : i + batch_size]).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        out.append(dino(x).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def render_224(env):
    fr = env.render()
    fr = np.ascontiguousarray(fr[::-1])
    return cv2.resize(fr, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_AREA)


def collect_task_data(env_name, pol_cls, n_ep=150, T=26, action_repeat=4, sigma=0.25, seed=0, ood=False):
    rng = np.random.RandomState(seed)
    env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_name="corner2")
    pol = pol_cls()
    frames = np.zeros((n_ep, T, IMG_SZ, IMG_SZ, 3), dtype=np.uint8)
    acts = np.zeros((n_ep, T - 1, ACT_DIM), dtype=np.float32)
    poses = np.zeros((n_ep, T, 7), dtype=np.float32)

    for ep in range(n_ep):
        obs, _ = env.reset(seed=int(seed * 1000 + ep))
        if ood:
            for _ in range(rng.randint(0, 12)):
                obs, _, _, _, _ = env.step(np.clip(pol.get_action(obs) + rng.randn(4) * 0.25, -1, 1))
        for t in range(T):
            frames[ep, t] = render_224(env)
            poses[ep, t] = obs[:7]
            if t < T - 1:
                if ood:
                    a = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
                else:
                    a = np.clip(pol.get_action(obs) + rng.randn(ACT_DIM) * sigma, -1.0, 1.0).astype(np.float32)
                acts[ep, t] = a
                for _ in range(action_repeat):
                    obs, _, _, _, _ = env.step(a)
    env.close()
    feats = extract_dino_features(frames.reshape(-1, IMG_SZ, IMG_SZ, 3)).reshape(n_ep, T, 384)
    return feats, acts, poses


class EncMLP(nn.Module):
    def __init__(self, d_in=384, d_z=D_Z):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, d_z))

    def forward(self, x):
        return self.net(x)


class PredMLP(nn.Module):
    def __init__(self, d_z=D_Z, da=ACT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z + da, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, d_z)
        )

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], -1))


def fit_dml_propensity(feats_tr, acts_tr, n_folds=4, epochs=250):
    N, T, D = feats_tr.shape
    x0 = torch.tensor(feats_tr[:, :-3].reshape(-1, D), device=DEVICE)
    a0 = torch.tensor(acts_tr[:, :-2].reshape(-1, ACT_DIM), device=DEVICE)
    mu_oof, std_oof = torch.zeros_like(a0), torch.ones_like(a0)
    folds = torch.chunk(torch.randperm(len(x0), device=DEVICE), n_folds)
    for k in range(n_folds):
        va, tr = folds[k], torch.cat([folds[j] for j in range(n_folds) if j != k])
        net = nn.Sequential(
            nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * ACT_DIM)
        ).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            bi = tr[torch.randint(0, len(tr), (256,), device=DEVICE)]
            o = net(x0[bi])
            mu, ls = o[:, :ACT_DIM], o[:, ACT_DIM:].clamp(-2.5, 1.0)
            loss = (0.5 * ((a0[bi] - mu) / torch.exp(ls)).pow(2) + ls).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ov = net(x0[va])
            mu_oof[va] = ov[:, :ACT_DIM]
            std_oof[va] = torch.exp(ov[:, ACT_DIM:].clamp(-2.5, 1.0))
    r2 = 1.0 - (a0 - mu_oof).pow(2).sum().item() / ((a0 - a0.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
    alpha = max(0.0, min(1.0, r2))
    return mu_oof.reshape(N, T - 3, ACT_DIM).cpu(), std_oof.reshape(N, T - 3, ACT_DIM).cpu(), r2, alpha


def ridge_probe(Z_tr, Y_tr, Z_te, Y_te):
    """Standardized Ridge probe with variance-weighted R^2 (matches exp4_metaworld_offline.py)."""
    mu = Z_tr.mean(0, keepdims=True)
    sd = Z_tr.std(0, keepdims=True) + 1e-6
    Zt = (Z_tr - mu) / sd
    Ze = (Z_te - mu) / sd
    # Pick best Ridge lambda via internal 80/20 split on probe-fit set (zero test leakage!)
    n_sp = max(1, int(0.8 * len(Zt)))
    X_a, Y_a = Zt[:n_sp], Y_tr[:n_sp]
    X_b, Y_b = Zt[n_sp:], Y_tr[n_sp:]
    Xa1 = np.concatenate([X_a, np.ones((len(X_a), 1), np.float32)], axis=1)
    best_lam, best_mse = 1.0, 1e18
    for lam in (0.1, 1.0, 10.0, 100.0):
        I = np.eye(Xa1.shape[1], dtype=np.float32)
        I[-1, -1] = 0.0
        W_try = np.linalg.solve(Xa1.T @ Xa1 + lam * I, Xa1.T @ Y_a)
        mse_try = float(np.mean((Y_b - (X_b @ W_try[:-1] + W_try[-1])) ** 2))
        if mse_try < best_mse:
            best_mse, best_lam = mse_try, lam
    X1 = np.concatenate([Zt, np.ones((len(Zt), 1), np.float32)], axis=1)
    I = np.eye(X1.shape[1], dtype=np.float32)
    I[-1, -1] = 0.0
    W = np.linalg.solve(X1.T @ X1 + best_lam * I, X1.T @ Y_tr)
    pred = Ze @ W[:-1] + W[-1]
    # Variance-weighted R^2 (avoids dividing by ~0 on fixed object axes like wall-mounted windows)
    r2_vw = 1.0 - float(np.sum((Y_te - pred) ** 2)) / (float(np.sum((Y_te - Y_te.mean(0, keepdims=True)) ** 2)) + 1e-8)
    # Also compute 3D hand-only R^2 (obs[:3])
    r2_hand = 1.0 - float(np.sum((Y_te[:, :3] - pred[:, :3]) ** 2)) / (float(np.sum((Y_te[:, :3] - Y_te[:, :3].mean(0, keepdims=True)) ** 2)) + 1e-8)
    return r2_vw, r2_hand, W[:-1], W[-1], mu, sd


def eval_shifted_cem(env_name, pol_cls, enc, pred, n_goals=8, seed=0):
    enc.eval()
    pred.eval()
    env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_name="corner2")
    pol = pol_cls()
    rng = np.random.RandomState(700 + seed)
    dists = []

    with torch.no_grad():
        for g in range(n_goals):
            obs_g, _ = env.reset(seed=5000 + g)
            for _ in range(rng.randint(6, 16)):
                a = np.clip(pol.get_action(obs_g) + rng.randn(4) * 0.55, -1, 1)
                for _ in range(4):
                    obs_g, _, _, _, _ = env.step(a)
            goal_pos = obs_g[:3].copy()
            gf = extract_dino_features(render_224(env)[None])
            z_goal = enc(torch.tensor(gf, device=DEVICE))

            obs, _ = env.reset(seed=5000 + g)
            best_d = 9.9
            for _ in range(10):
                cf = extract_dino_features(render_224(env)[None])
                z0 = enc(torch.tensor(cf, device=DEVICE))
                H_p, N_c = 3, 64
                mu = torch.zeros(H_p, ACT_DIM, device=DEVICE)
                sd = torch.ones(H_p, ACT_DIM, device=DEVICE) * 0.7
                for _ in range(3):
                    a_s = (mu.unsqueeze(0) + sd.unsqueeze(0) * torch.randn(N_c, H_p, ACT_DIM, device=DEVICE)).clamp(-1, 1)
                    zr = z0.expand(N_c, -1)
                    for k in range(H_p):
                        zr = pred(zr, a_s[:, k])
                    cost = (zr - z_goal).pow(2).sum(-1)
                    elites = a_s[torch.argsort(cost)[:10]]
                    mu, sd = elites.mean(0), elites.std(0).clamp(min=0.05)
                act = mu[0].cpu().numpy()
                for _ in range(4):
                    obs, _, _, _, _ = env.step(act)
                best_d = min(best_d, float(np.linalg.norm(obs[:3] - goal_pos)))
            dists.append(best_d)
    env.close()
    return float(np.mean(dists))


def main():
    tasks = [
        ("window-open-v3", SawyerWindowOpenV3Policy),
        ("drawer-open-v3", SawyerDrawerOpenV3Policy),
        ("push-v3", SawyerPushV3Policy),
    ]
    steps, seeds = 1500, 3
    results = {}
    t_all = time.time()

    for env_name, pol_cls in tasks:
        t0 = time.time()
        print(f"\n=== {env_name}: Collecting 150 offline + 40 OOD episodes @ 224x224 DINOv2 ===", flush=True)
        f_tr, a_tr, p_tr = collect_task_data(env_name, pol_cls, n_ep=150, T=26, seed=10, ood=False)
        f_ood, a_ood, p_ood = collect_task_data(env_name, pol_cls, n_ep=40, T=26, seed=99, ood=True)
        mu_oof, std_oof, r2_oof, alpha = fit_dml_propensity(f_tr, a_tr)
        print(f"  DML Propensity R^2_OOF = {r2_oof:.3f} (alpha = {alpha:.3f})", flush=True)

        models = ["LeWM (SIGReg)", "A2-JEPA Offline (LeWM+30*IDM)", "ACE-JEPA (Marginal)", "Causal-JEPA (DML Backdoor)"]
        task_res = {m: [] for m in models}
        F_tr_t = torch.tensor(f_tr, device=DEVICE)
        A_tr_t = torch.tensor(a_tr, device=DEVICE)
        mu_oof_g = mu_oof.to(DEVICE)
        std_oof_g = std_oof.to(DEVICE)
        N, T = f_tr.shape[:2]
        H = 3
        h_idx_x = torch.arange(H + 1, device=DEVICE).unsqueeze(0)
        h_idx_a = torch.arange(H, device=DEVICE).unsqueeze(0)

        for seed in range(seeds):
            for mname in models:
                torch.manual_seed(seed)
                np.random.seed(seed)
                enc, pred = EncMLP().to(DEVICE), PredMLP().to(DEVICE)
                idm = nn.Sequential(nn.Linear(2 * D_Z, 128), nn.SiLU(), nn.Linear(128, ACT_DIM)).to(DEVICE) if "IDM" in mname else None
                params = list(enc.parameters()) + list(pred.parameters()) + (list(idm.parameters()) if idm else [])
                opt = torch.optim.Adam(params, lr=2e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

                for _ in range(steps):
                    ei = torch.randint(0, N, (64,), device=DEVICE)
                    ti = torch.randint(0, T - 1 - H, (64,), device=DEVICE)
                    xb = F_tr_t[ei.unsqueeze(1), ti.unsqueeze(1) + h_idx_x]
                    ab = A_tr_t[ei.unsqueeze(1), ti.unsqueeze(1) + h_idx_a]
                    if "LeWM" in mname or "IDM" in mname:
                        z = enc(xb.flatten(0, 1)).reshape(64, H + 1, D_Z)
                        zh, lp = z[:, 0], 0.0
                        for k in range(H):
                            zh = pred(zh, ab[:, k])
                            lp = lp + (zh - z[:, k + 1]).pow(2).sum(-1).mean() / H
                        zf = z.reshape(-1, D_Z)
                        zc = zf - zf.mean(0, keepdim=True)
                        cov = (zc.T @ zc) / (len(zf) - 1)
                        loss = lp + 0.5 * (zf.mean(0).pow(2).mean() + (cov - torch.eye(D_Z, device=DEVICE)).pow(2).mean())
                        if idm is not None:
                            loss = loss + 30.0 * F.mse_loss(idm(torch.cat([z[:, :-1], z[:, 1:]], -1)), ab)
                    else:
                        use_dml = "Causal" in mname
                        mb = mu_oof_g[ei, ti] if use_dml else None
                        sb = std_oof_g[ei, ti] if use_dml else None
                        loss, _ = causal_jepa_loss(
                            enc, None, pred, lambda b: b, xb, ab,
                            t_anchor=0, n_neg=31, sigma_y=0.06, sigma_b=0.04, tau=0.25, lam_anc=0.10, beta_y=0.008, lag=0,
                            mu_oof=mb, std_oof=sb, alpha_dml=alpha if use_dml else 0.0,
                        )
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()
                    sched.step()

                enc.eval()
                pred.eval()
                with torch.no_grad():
                    Z_ood = enc(torch.tensor(f_ood.reshape(-1, 384), device=DEVICE)).cpu().numpy().reshape(40, T, D_Z)
                    r2_pose, r2_hand, Wp, bp, zmu, zsd = ridge_probe(
                        Z_ood[:20].reshape(-1, D_Z), p_ood[:20].reshape(-1, 7),
                        Z_ood[20:].reshape(-1, D_Z), p_ood[20:].reshape(-1, 7),
                    )
                    zr = torch.tensor(Z_ood[20:, 0], device=DEVICE)
                    for k in range(3):
                        zr = pred(zr, torch.tensor(a_ood[20:, k], device=DEVICE))
                    p3_hat = ((zr.cpu().numpy() - zmu) / zsd) @ Wp + bp
                    ood_mse = float(np.mean((p3_hat - p_ood[20:, 3]) ** 2))
                    d_hat = p3_hat[:, :3] - p_ood[20:, 0, :3]
                    d_tru = p_ood[20:, 3, :3] - p_ood[20:, 0, :3]
                    cos = float(np.mean(np.sum(d_hat * d_tru, -1) / (np.linalg.norm(d_hat, axis=-1) * np.linalg.norm(d_tru, axis=-1) + 1e-8)))
                cem = eval_shifted_cem(env_name, pol_cls, enc, pred, n_goals=8, seed=seed)
                row = {"r2_pose": round(r2_pose, 3), "r2_hand": round(r2_hand, 3), "ood_mse": round(ood_mse, 5), "act_cos": round(cos, 3), "cem": round(cem, 3)}
                task_res[mname].append(row)
                print(f"    [seed {seed}] {mname:30s} | PoseR2={row['r2_pose']:.3f} HandR2={row['r2_hand']:.3f} | OOD_MSE={row['ood_mse']:.5f} | ActCos={row['act_cos']:.3f} | CEM={row['cem']:.3f}", flush=True)

        summary = {
            m: {k: [round(float(np.mean([r[k] for r in rows])), 4), round(float(np.std([r[k] for r in rows])), 4)] for k in rows[0]}
            for m, rows in task_res.items()
        }
        results[env_name] = {"r2_oof": round(r2_oof, 3), "alpha": round(alpha, 3), "summary": summary, "rows": task_res}
        print(f"--- {env_name} ({time.time()-t0:.0f}s) ---", flush=True)
        for m, s in summary.items():
            print(f"  {m:30s} | PoseR2={s['r2_pose'][0]:.3f}±{s['r2_pose'][1]:.3f} | OOD_MSE={s['ood_mse'][0]:.5f} | ActCos={s['act_cos'][0]:.3f} | CEM={s['cem'][0]:.3f}", flush=True)

    results["elapsed_sec"] = round(time.time() - t_all, 1)
    print("\n=== JSON_START ===")
    print(json.dumps(results, indent=2))
    print("=== JSON_END ===")


if __name__ == "__main__":
    main()
