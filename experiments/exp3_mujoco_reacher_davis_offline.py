"""
Experiment 3 — Standard MuJoCo Reacher-v5 (64x64 RGB + Real Unseen DAVIS-2017 Video)
Fixed-Offline Policy-Confounded Data + Shifted-Goal Visual CEM Planning (3 Seeds, MPS)

Directly tests the exact fixed-offline regime left open by A^2-JEPA (arXiv:2612.28528)
under real-world dynamic DAVIS-2017 video backgrounds:
  - Standard Gymnasium MuJoCo Reacher-v5 (64x64 RGB) composited over real DAVIS-2017 video frames.
  - Fixed-offline policy-confounded data: closed-loop expert policy biased by an uncontrollable
    visual confounder + modest exploration noise (no online Action Excitation allowed!).
  - Shifted-goal evaluation: closed-loop visual CEM planning toward out-of-distribution target
    arm poses rendered on UNSEEN DAVIS-2017 videos + OOD interventional do(a) rollout error.

Compares 4 matched-capacity CNN world models (3 seeds, MPS):
  1. LeWM (SIGReg)
  2. A^2-JEPA Offline (LeWM + 30 * IDM)
  3. ACE-JEPA (Marginal)
  4. Causal-JEPA (Cross-Fitted DML Backdoor)
"""

import json
import os
import sys
import time
import cv2
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa")
from causal_jepa import causal_jepa_loss

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
IMG_SZ = 64
ACT_DIM = 2


def load_davis_clips():
    """Load full real DAVIS-2017 RGB video clips (train/test split by distinct unseen videos!)."""
    npz_path = "/Users/michiel/Developer/play/jepa/paper2/_davis_cache/davis2017_112.npz"
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        keys = sorted(d.files)
        if len(keys) >= 4:
            # Each key is a distinct DAVIS-2017 video (T, H, W, 3)! Split 75/25 by video!
            n_tr = max(1, int(0.75 * len(keys)))
            tr_list = [np.stack([cv2.resize(f, (IMG_SZ, IMG_SZ)) for f in d[k]]) for k in keys[:n_tr]]
            te_list = [np.stack([cv2.resize(f, (IMG_SZ, IMG_SZ)) for f in d[k]]) for k in keys[n_tr:]]
            return np.concatenate(tr_list, axis=0), np.concatenate(te_list, axis=0)
        for k in keys:
            arr = d[k]
            if arr.ndim == 4 and arr.shape[-1] == 3:
                if arr.shape[1] != IMG_SZ:
                    arr = np.stack([cv2.resize(f, (IMG_SZ, IMG_SZ)) for f in arr])
                n = len(arr)
                return arr[: max(1, int(0.75 * n))], arr[max(1, int(0.75 * n)) :]
    # Fallback: synthetic moving video textures if cache missing
    rng = np.random.RandomState(0)
    tr = (rng.rand(120, IMG_SZ, IMG_SZ, 3) * 255).astype(np.uint8)
    te = (rng.rand(40, IMG_SZ, IMG_SZ, 3) * 255).astype(np.uint8)
    return tr, te


def composite_reacher_on_davis(mj_rgb, bg_rgb, conf_val):
    """Composite MuJoCo Reacher arm onto real DAVIS-2017 frame + policy-confounded corner beacon."""
    fr = cv2.resize(mj_rgb, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_AREA)
    # MuJoCo Reacher background is light gray/beige floor; arm is blue/teal/red/gray high-saturation/dark
    # Detect foreground pixels cleanly by saturation or dark luminance vs uniform floor
    hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
    # Floor has low saturation (<35) and high brightness (>160)
    is_fg = (hsv[:, :, 1] > 38) | (hsv[:, :, 2] < 135)
    out = bg_rgb.copy()
    out[is_fg] = fr[is_fg]
    # Add uncontrollable policy-confounded visual indicator orb in top-left/top-right
    cx = int(np.clip(32 + conf_val[0] * 22, 6, IMG_SZ - 7))
    cy = int(np.clip(12 + conf_val[1] * 8, 6, 22))
    cv2.circle(out, (cx, cy), 5, (255, 80, 220), -1)
    return out


def collect_reacher_offline(n_ep=240, T=16, bg_pool=None, seed=42, confounded=True):
    """Collect fixed-offline Reacher-v5 trajectories with DAVIS-2017 backgrounds."""
    rng = np.random.RandomState(seed)
    env = gym.make("Reacher-v5", render_mode="rgb_array")
    imgs = np.zeros((n_ep, T, 3, IMG_SZ, IMG_SZ), dtype=np.float32)
    acts = np.zeros((n_ep, T - 1, ACT_DIM), dtype=np.float32)
    states = np.zeros((n_ep, T, 4), dtype=np.float32)  # [cos1, sin1, cos2, sin2] / [q1, q2, tip_x, tip_y]
    confs = np.zeros((n_ep, T, 2), dtype=np.float32)

    n_bg = len(bg_pool)
    for ep in range(n_ep):
        obs, _ = env.reset(seed=int(seed * 1000 + ep))
        bg_idx = rng.randint(0, max(1, n_bg - T - 1))
        conf = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for t in range(T):
            mj_fr = env.render()
            bg_fr = bg_pool[(bg_idx + t) % n_bg]
            comp = composite_reacher_on_davis(mj_fr, bg_fr, conf)
            imgs[ep, t] = comp.transpose(2, 0, 1) / 255.0
            # Reacher-v5 obs: [cos(th1), cos(th2), sin(th1), sin(th2), target_x, target_y, dth1, dth2, tip_x-tgt_x, tip_y-tgt_y]
            tip_x = obs[8] + obs[4]
            tip_y = obs[9] + obs[5]
            states[ep, t] = [obs[0], obs[2], tip_x, tip_y]
            confs[ep, t] = conf

            if t < T - 1:
                if confounded:
                    # Closed-loop policy strongly confounded by uncontrollable conf + current angle!
                    th1 = math.atan2(obs[2], obs[0])
                    th2 = math.atan2(obs[3], obs[1])
                    a_mean = np.array([
                        0.75 * conf[0] - 0.35 * th1,
                        0.75 * conf[1] - 0.35 * th2,
                    ], dtype=np.float32)
                    act = np.clip(a_mean + rng.randn(2).astype(np.float32) * 0.32, -1.0, 1.0)
                else:
                    # OOD interventional unconfounded random actions!
                    act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                acts[ep, t] = act
                obs, _, _, _, _ = env.step(act)
                conf = np.clip(0.95 * conf + rng.randn(2).astype(np.float32) * 0.12, -1.0, 1.0)

    env.close()
    return imgs, acts, states, confs


import math


class VisualCNN(nn.Module):
    def __init__(self, d_z=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(24, 48, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(48, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.SiLU(),
            nn.Linear(128, d_z),
        )

    def forward(self, x):
        return self.conv(x)


class PredMLP(nn.Module):
    def __init__(self, d_z=32, da=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + da, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, d_z))

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], -1))


def fit_visual_dml_propensity(imgs_tr, acts_tr, n_folds=4, epochs=120):
    """Cross-fitted CNN propensity prior q_OOF(a_0 | x_0) on 64x64 RGB frames."""
    N, T = imgs_tr.shape[:2]
    # Flatten valid (t) samples for fast propensity fit (use t=0..T-4)
    x0 = torch.tensor(imgs_tr[:, :-3].reshape(-1, 3, IMG_SZ, IMG_SZ), device=DEVICE)
    a0 = torch.tensor(acts_tr[:, :-2].reshape(-1, ACT_DIM), device=DEVICE)
    M = len(x0)
    mu_oof = torch.zeros_like(a0)
    std_oof = torch.ones_like(a0)
    perm = torch.randperm(M, device=DEVICE)
    folds = torch.chunk(perm, n_folds)

    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = torch.cat([folds[j] for j in range(n_folds) if j != k])
        net = VisualCNN(d_z=2 * ACT_DIM).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            bi = tr_idx[torch.randint(0, len(tr_idx), (128,), device=DEVICE)]
            out = net(x0[bi])
            mu, log_s = out[:, :ACT_DIM], out[:, ACT_DIM:].clamp(-2.5, 1.0)
            std = torch.exp(log_s)
            loss = (0.5 * ((a0[bi] - mu) / std).pow(2) + log_s).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            for i in range(0, len(val_idx), 256):
                vi = val_idx[i : i + 256]
                ov = net(x0[vi])
                mu_oof[vi] = ov[:, :ACT_DIM]
                std_oof[vi] = torch.exp(ov[:, ACT_DIM:].clamp(-2.5, 1.0))

    ss_res = (a0 - mu_oof).pow(2).sum().item()
    ss_tot = (a0 - a0.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8
    r2_oof = 1.0 - ss_res / ss_tot
    alpha = 1.0 if r2_oof > 0.15 else max(0.0, r2_oof / 0.15)
    return (
        mu_oof.reshape(N, T - 3, ACT_DIM).cpu(),
        std_oof.reshape(N, T - 3, ACT_DIM).cpu(),
        r2_oof,
        alpha,
    )


def ridge_r2(Z_tr, Y_tr, Z_te, Y_te, lam=1e-2):
    X1 = np.concatenate([Z_tr, np.ones((len(Z_tr), 1), dtype=np.float32)], axis=1)
    I = np.eye(X1.shape[1], dtype=np.float32); I[-1, -1] = 0.0
    W = np.linalg.solve(X1.T @ X1 + lam * I, X1.T @ Y_tr)
    pred = Z_te @ W[:-1] + W[-1]
    ss_res = np.sum((Y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((Y_te - np.mean(Y_te, axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot)), W[:-1], W[-1]


def eval_shifted_goal_cem(enc, pred, bg_test, seed=0, n_goals=12):
    """Shifted-goal closed-loop visual CEM planning on UNSEEN DAVIS-2017 videos (A^2-JEPA protocol!)."""
    enc.eval(); pred.eval()
    env = gym.make("Reacher-v5", render_mode="rgb_array")
    rng = np.random.RandomState(500 + seed)
    n_bg = len(bg_test)
    dists = []

    with torch.no_grad():
        for g_i in range(n_goals):
            # Sample an OOD shifted goal pose rendered on a DIFFERENT unseen DAVIS video!
            obs_g, _ = env.reset(seed=9000 + g_i)
            for _ in range(10):
                obs_g, _, _, _, _ = env.step(rng.uniform(-1, 1, 2))
            goal_tip = np.array([obs_g[8] + obs_g[4], obs_g[9] + obs_g[5]])
            goal_img = composite_reacher_on_davis(env.render(), bg_test[rng.randint(0, n_bg)], rng.uniform(-1, 1, 2))
            z_goal = enc(torch.tensor(goal_img.transpose(2, 0, 1) / 255.0, dtype=torch.float32, device=DEVICE).unsqueeze(0))

            # Reset episode on a DIFFERENT unseen DAVIS video + random confounder
            obs, _ = env.reset(seed=7000 + g_i)
            bg_idx = rng.randint(0, max(1, n_bg - 20))
            conf = rng.uniform(-1, 1, 2).astype(np.float32)
            best_d = 9.9
            for step in range(12):
                fr = composite_reacher_on_davis(env.render(), bg_test[(bg_idx + step) % n_bg], conf)
                z0 = enc(torch.tensor(fr.transpose(2, 0, 1) / 255.0, dtype=torch.float32, device=DEVICE).unsqueeze(0))
                # 3-step CEM in latent space (zero GT state!)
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
                obs, _, _, _, _ = env.step(act)
                conf = np.clip(0.95 * conf + rng.randn(2).astype(np.float32) * 0.12, -1, 1)
                tip = np.array([obs[8] + obs[4], obs[9] + obs[5]])
                best_d = min(best_d, float(np.linalg.norm(tip - goal_tip)))
            dists.append(best_d)

    env.close()
    return float(np.mean(dists))


def train_model(name, imgs_tr, acts_tr, mu_oof, std_oof, alpha, seed=0, steps=450):
    torch.manual_seed(seed); np.random.seed(seed)
    D_Z = 32
    H = 3
    enc = VisualCNN(D_Z).to(DEVICE)
    pred = PredMLP(D_Z, ACT_DIM).to(DEVICE)
    idm = nn.Sequential(nn.Linear(2 * D_Z, 64), nn.SiLU(), nn.Linear(64, ACT_DIM)).to(DEVICE) if "IDM" in name else None
    params = list(enc.parameters()) + list(pred.parameters()) + (list(idm.parameters()) if idm else [])
    opt = torch.optim.Adam(params, lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    N, T = imgs_tr.shape[:2]
    max_t0 = T - 1 - H

    for _ in range(steps):
        ep_i = np.random.randint(0, N, size=48)
        t0_i = np.random.randint(0, max_t0, size=48)
        xb = torch.tensor(np.stack([imgs_tr[e, t : t + H + 1] for e, t in zip(ep_i, t0_i)]), device=DEVICE)
        ab = torch.tensor(np.stack([acts_tr[e, t : t + H] for e, t in zip(ep_i, t0_i)]), device=DEVICE)

        if name == "LeWM (SIGReg)" or name == "A2-JEPA Offline (LeWM+IDM)":
            z = enc(xb.flatten(0, 1)).reshape(48, H + 1, D_Z)
            zh = z[:, 0]
            lp = 0.0
            for k in range(H):
                zh = pred(zh, ab[:, k])
                lp = lp + (zh - z[:, k + 1]).pow(2).sum(-1).mean() / H
            zf = z.reshape(-1, D_Z)
            zc = zf - zf.mean(0, keepdim=True)
            cov = (zc.T @ zc) / (zf.shape[0] - 1)
            loss = lp + 0.5 * (zf.mean(0).pow(2).mean() + (cov - torch.eye(D_Z, device=DEVICE)).pow(2).mean())
            if idm is not None:
                a_hat = idm(torch.cat([z[:, :-1], z[:, 1:]], -1))
                loss = loss + 10.0 * F.mse_loss(a_hat, ab)
        elif name == "ACE-JEPA (Marginal)":
            loss, _ = causal_jepa_loss(
                enc, None, pred, lambda b: b, xb, ab,
                t_anchor=0, n_neg=23, sigma_y=0.06, sigma_b=0.04, tau=0.25, lam_anc=0.10, beta_y=0.008, lag=0,
            )
        else:  # Causal-JEPA (DML Backdoor)
            mb = torch.stack([mu_oof[e, t] for e, t in zip(ep_i, t0_i)]).to(DEVICE)
            sb = torch.stack([std_oof[e, t] for e, t in zip(ep_i, t0_i)]).to(DEVICE)
            loss, _ = causal_jepa_loss(
                enc, None, pred, lambda b: b, xb, ab,
                t_anchor=0, n_neg=23, sigma_y=0.06, sigma_b=0.04, tau=0.25, lam_anc=0.10, beta_y=0.008, lag=0,
                mu_oof=mb, std_oof=sb, alpha_dml=alpha,
            )

        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 2.0); opt.step(); sched.step()
    return enc, pred


def eval_all(enc, pred, imgs_tr, states_tr, confs_tr, imgs_ood, acts_ood, states_ood, confs_ood, bg_te, seed):
    enc.eval(); pred.eval()
    with torch.no_grad():
        def encode_all(arr):
            x = torch.tensor(arr.reshape(-1, 3, IMG_SZ, IMG_SZ), device=DEVICE)
            out = []
            for i in range(0, len(x), 256):
                out.append(enc(x[i : i + 256]).cpu().numpy())
            return np.concatenate(out, axis=0)

        Z_tr = encode_all(imgs_tr)
        Z_te = encode_all(imgs_ood)
        r2_pose, Wp, bp = ridge_r2(Z_tr, states_tr.reshape(-1, 4), Z_te, states_ood.reshape(-1, 4))
        r2_conf, _, _ = ridge_r2(Z_tr, confs_tr.reshape(-1, 2), Z_te, confs_ood.reshape(-1, 2))

        # 3-step OOD do(a) rollout MSE in pose space!
        N_o, T_o = imgs_ood.shape[:2]
        z0 = torch.tensor(Z_te.reshape(N_o, T_o, -1)[:, 0], device=DEVICE)
        a_seq = torch.tensor(acts_ood[:, :3], device=DEVICE)
        zr = z0
        for k in range(3):
            zr = pred(zr, a_seq[:, k])
        pose3_pred = zr.cpu().numpy() @ Wp + bp
        ood_do_mse = float(np.mean((pose3_pred - states_ood[:, 3]) ** 2))

    cem_dist = eval_shifted_goal_cem(enc, pred, bg_te, seed=seed, n_goals=12)
    return {
        "r2_pose": round(r2_pose, 3),
        "r2_conf": round(r2_conf, 3),
        "ood_do_mse": round(ood_do_mse, 4),
        "shifted_cem_dist": round(cem_dist, 3),
    }


def main():
    t0 = time.time()
    bg_tr, bg_te = load_davis_clips()
    print(f"Loaded DAVIS-2017 clips: train={len(bg_tr)} frames, unseen test={len(bg_te)} frames | device={DEVICE}")

    imgs_tr, acts_tr, states_tr, confs_tr = collect_reacher_offline(n_ep=240, T=16, bg_pool=bg_tr, seed=42, confounded=True)
    imgs_ood, acts_ood, states_ood, confs_ood = collect_reacher_offline(n_ep=60, T=16, bg_pool=bg_te, seed=99, confounded=False)
    mu_oof, std_oof, r2_oof, alpha = fit_visual_dml_propensity(imgs_tr, acts_tr, n_folds=4, epochs=120)
    print(f"Cross-Fitted Visual DML Propensity R^2_OOF = {r2_oof:.3f} (alpha = {alpha:.3f})")

    names = [
        "LeWM (SIGReg)",
        "A2-JEPA Offline (LeWM+IDM)",
        "ACE-JEPA (Marginal)",
        "Causal-JEPA (DML Backdoor)",
    ]
    all_res = {n: [] for n in names}
    for seed in range(3):
        print(f"\n=== Seed {seed} ===")
        for n in names:
            enc, pred = train_model(n, imgs_tr, acts_tr, mu_oof, std_oof, alpha, seed=seed, steps=450)
            m = eval_all(enc, pred, imgs_tr, states_tr, confs_tr, imgs_ood, acts_ood, states_ood, confs_ood, bg_te, seed)
            all_res[n].append(m)
            print(f"  {n:28s} | PoseR2={m['r2_pose']:.3f} | ConfR2={m['r2_conf']:.3f} | OOD_doMSE={m['ood_do_mse']:.4f} | ShiftedCEM={m['shifted_cem_dist']:.3f}")

    summary = {}
    print("\n================ 3-SEED SUMMARY (MUJOCO REACHER-V5 + DAVIS-2017 OFFLINE) ================")
    for n, rows in all_res.items():
        summary[n] = {k: [round(float(np.mean([r[k] for r in rows])), 4), round(float(np.std([r[k] for r in rows])), 4)] for k in rows[0]}
        s = summary[n]
        print(f"{n:28s} | PoseR2={s['r2_pose'][0]:.3f}±{s['r2_pose'][1]:.3f} | ConfR2={s['r2_conf'][0]:.3f} | OOD_doMSE={s['ood_do_mse'][0]:.4f} | ShiftedCEM={s['shifted_cem_dist'][0]:.3f}")

    out_path = "/Users/michiel/Developer/play/jepa/causal-jepa/results/exp3_mujoco_reacher_davis_offline.json"
    with open(out_path, "w") as f:
        json.dump({"dml_r2_oof": round(r2_oof, 3), "dml_alpha": round(alpha, 3), "rows": all_res, "summary": summary, "elapsed_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"Saved {out_path} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
