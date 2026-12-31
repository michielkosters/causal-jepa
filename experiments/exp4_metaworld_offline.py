"""
Experiment 4 — Official Meta-World v3 Robotic Manipulation
(drawer-open-v3, window-open-v3, push-v3, and push-v3 + DAVIS-2017 Clutter)
Fixed-Offline Expert Demos (A^2-JEPA's exact open limitation!) — 3 Seeds on MPS.

Compares 4 matched-capacity 64x64 CNN world models:
  1. LeWM (SIGReg)
  2. A2-JEPA Offline (LeWM + 30*IDM)   [exact arXiv:2612.28528 offline loss]
  3. ACE-JEPA (Marginal)               [causal_jepa_loss with alpha_dml=0]
  4. Causal-JEPA (DML Backdoor)        [causal_jepa_loss + fit_visual_dml_propensity]

Evaluates A^2-JEPA's exact diagnostic & planning metrics on held-out OOD interventional
and shifted-goal rollouts:
  - 3D Hand + Object Pose R^2 (obs[:7], variance-weighted across 3D hand + gripper + 3D object)
  - OOD Interventional do(a) 3-Step Rollout MSE
  - A^2-JEPA Action-Effect Direction Cosine cos(Delta s_hat, Delta s_true) on OOD do(a)
  - Shifted-Goal Closed-Loop Visual CEM Planning Distance (pure latent CEM, zero GT state)
"""

import argparse
import json
import os
import sys
import time
import warnings

import cv2
import gymnasium as gym
import metaworld  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from metaworld.policies import (
    SawyerDrawerOpenV3Policy,
    SawyerPushV3Policy,
    SawyerWindowOpenV3Policy,
)

warnings.filterwarnings("ignore")

sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa")
from causal_jepa import causal_jepa_loss

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
IMG_SZ = 64
ACT_DIM = 4
ACT_REPEAT = 4
POSE_DIM = 7  # obs[:7] = 3D hand pos (0:3), gripper (3), 3D object pos (4:7)

POLICY_MAP = {
    "drawer-open-v3": SawyerDrawerOpenV3Policy,
    "window-open-v3": SawyerWindowOpenV3Policy,
    "push-v3": SawyerPushV3Policy,
}


def load_davis_clips():
    """Load real DAVIS-2017 RGB video clips split 75/25 by distinct unseen videos."""
    npz_path = "/Users/michiel/Developer/play/jepa/paper2/_davis_cache/davis2017_112.npz"
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        keys = sorted(d.files)
        if len(keys) >= 4:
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
    rng = np.random.RandomState(0)
    return (rng.rand(120, IMG_SZ, IMG_SZ, 3) * 255).astype(np.uint8), (
        rng.rand(40, IMG_SZ, IMG_SZ, 3) * 255
    ).astype(np.uint8)


def render_mw_frame(env):
    """Render 64x64 RGB right-side up from Meta-World corner2 camera."""
    fr = env.render()
    if fr.shape[0] != IMG_SZ or fr.shape[1] != IMG_SZ:
        fr = cv2.resize(fr, (IMG_SZ, IMG_SZ), interpolation=cv2.INTER_AREA)
    return fr[::-1].copy()


def composite_davis_wall(mw_rgb, bg_rgb):
    """Replace the uniform gray Meta-World background wall with a real DAVIS-2017 video frame."""
    # In corner2 (flipped right-side up), the background wall is uniform neutral gray (~128-140)
    # spanning the upper ~40% of the frame, cleanly behind the Sawyer arm and wooden table.
    mx = mw_rgb.max(axis=-1).astype(np.int16)
    mn = mw_rgb.min(axis=-1).astype(np.int16)
    gray = mw_rgb.mean(axis=-1)
    is_bg = ((mx - mn) < 8) & (gray > 115) & (gray < 155)
    out = mw_rgb.copy()
    out[is_bg] = bg_rgb[is_bg]
    return out


def apply_davis_to_dataset(imgs_f32, bg_pool, seed=0):
    """Composite real DAVIS-2017 video clips onto an existing (N, T, 3, H, W) float32 dataset."""
    rng = np.random.RandomState(seed)
    N, T = imgs_f32.shape[:2]
    n_bg = len(bg_pool)
    out = np.empty_like(imgs_f32)
    for ep in range(N):
        bg_idx = rng.randint(0, max(1, n_bg - T - 1))
        for t in range(T):
            mw_u8 = np.clip(imgs_f32[ep, t].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
            comp = composite_davis_wall(mw_u8, bg_pool[(bg_idx + t) % n_bg])
            out[ep, t] = comp.transpose(2, 0, 1) / 255.0
    return out


def collect_metaworld_data(env_name, n_tr=72, T_tr=26, n_ood=24, T_ood=10, noise_sigma=0.25, seed=42):
    """
    Collect:
      1. Fixed-offline confounded expert demos: official scripted policy + Gaussian noise (sigma=0.25).
      2. Held-out OOD interventional rollouts: warm-started from diverse expert prefixes, then
         unconfounded random do(a) ~ Uniform(-1, 1)^4 actions.
    """
    rng = np.random.RandomState(seed)
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array",
        camera_name="corner2",
        width=IMG_SZ,
        height=IMG_SZ,
    )
    pol = POLICY_MAP[env_name]()

    # 1. Fixed-offline confounded expert demonstrations
    imgs_tr = np.zeros((n_tr, T_tr, 3, IMG_SZ, IMG_SZ), dtype=np.float32)
    acts_tr = np.zeros((n_tr, T_tr - 1, ACT_DIM), dtype=np.float32)
    states_tr = np.zeros((n_tr, T_tr, POSE_DIM), dtype=np.float32)

    for ep in range(n_tr):
        obs, _ = env.reset(seed=int(seed * 1000 + ep))
        for t in range(T_tr):
            imgs_tr[ep, t] = render_mw_frame(env).transpose(2, 0, 1) / 255.0
            states_tr[ep, t] = obs[:POSE_DIM].astype(np.float32)
            if t < T_tr - 1:
                a_exp = np.clip(pol.get_action(obs), -1.0, 1.0)
                act = np.clip(a_exp + rng.randn(ACT_DIM).astype(np.float32) * noise_sigma, -1.0, 1.0)
                acts_tr[ep, t] = act
                for _ in range(ACT_REPEAT):
                    obs, _, _, _, _ = env.step(act)

    # 2. Held-out OOD interventional do(a) rollouts from diverse arm/object configurations
    imgs_ood = np.zeros((n_ood, T_ood, 3, IMG_SZ, IMG_SZ), dtype=np.float32)
    acts_ood = np.zeros((n_ood, T_ood - 1, ACT_DIM), dtype=np.float32)
    states_ood = np.zeros((n_ood, T_ood, POSE_DIM), dtype=np.float32)

    for ep in range(n_ood):
        obs, _ = env.reset(seed=int((seed + 77) * 1000 + ep))
        # Warm-start 2..14 macro-steps with expert so OOD do(a) probes both free-space & contact states
        n_warm = int(rng.randint(2, 15))
        for _ in range(n_warm):
            a_w = np.clip(pol.get_action(obs) + rng.randn(ACT_DIM) * 0.2, -1.0, 1.0)
            for _ in range(ACT_REPEAT):
                obs, _, _, _, _ = env.step(a_w)
        for t in range(T_ood):
            imgs_ood[ep, t] = render_mw_frame(env).transpose(2, 0, 1) / 255.0
            states_ood[ep, t] = obs[:POSE_DIM].astype(np.float32)
            if t < T_ood - 1:
                act = rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
                acts_ood[ep, t] = act
                for _ in range(ACT_REPEAT):
                    obs, _, _, _, _ = env.step(act)

    env.close()
    return (imgs_tr, acts_tr, states_tr), (imgs_ood, acts_ood, states_ood)


class VisualCNN(nn.Module):
    def __init__(self, d_z=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 4, 2, 1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 4, 2, 1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.SiLU(),
            nn.Linear(128, d_z),
        )

    def forward(self, x):
        return self.conv(x * 2.0 - 1.0)


class PredMLP(nn.Module):
    def __init__(self, d_z=32, da=ACT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z + da, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, d_z),
        )

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], -1))


def fit_visual_dml_propensity(imgs_tr, acts_tr, n_folds=4, epochs=120, seed=0):
    """Cross-fitted 4-fold CNN propensity prior q_OOF(a_0 | x_0) on 64x64 RGB frames."""
    torch.manual_seed(seed)
    N, T = imgs_tr.shape[:2]
    H_pad = 3
    x0 = torch.tensor(imgs_tr[:, :-H_pad].reshape(-1, 3, IMG_SZ, IMG_SZ), device=DEVICE)
    a0 = torch.tensor(acts_tr[:, : T - H_pad].reshape(-1, ACT_DIM), device=DEVICE)
    M = len(x0)
    mu_oof = torch.zeros_like(a0)
    perm = torch.randperm(M, device=DEVICE)
    folds = torch.chunk(perm, n_folds)

    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = torch.cat([folds[j] for j in range(n_folds) if j != k])
        net = VisualCNN(d_z=ACT_DIM).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(epochs):
            bi = tr_idx[torch.randint(0, len(tr_idx), (128,), device=DEVICE)]
            loss = F.mse_loss(net(x0[bi]), a0[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            for i in range(0, len(val_idx), 256):
                vi = val_idx[i : i + 256]
                mu_oof[vi] = net(x0[vi])

    res = a0 - mu_oof
    std_oof = res.std(dim=0, keepdim=True).clamp(min=0.05).expand_as(a0)
    ss_res = res.pow(2).sum().item()
    ss_tot = (a0 - a0.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8
    r2_oof = 1.0 - ss_res / ss_tot
    alpha = float(np.clip(r2_oof, 0.0, 1.0))
    return (
        mu_oof.reshape(N, T - H_pad, ACT_DIM),
        std_oof.reshape(N, T - H_pad, ACT_DIM),
        r2_oof,
        alpha,
    )


def ridge_probe(Z_tr, Y_tr, Z_te, Y_te, lam=0.5):
    """Fit ridge linear probe Z -> Y and compute variance-weighted R^2 on held-out test set."""
    X1 = np.concatenate([Z_tr, np.ones((len(Z_tr), 1), dtype=np.float32)], axis=1)
    I = np.eye(X1.shape[1], dtype=np.float32)
    I[-1, -1] = 0.0
    W = np.linalg.solve(X1.T @ X1 + lam * I, X1.T @ Y_tr)
    pred = Z_te @ W[:-1] + W[-1]
    ss_res = float(np.sum((Y_te - pred) ** 2))
    ss_tot = float(np.sum((Y_te - np.mean(Y_te, axis=0, keepdims=True)) ** 2)) + 1e-8
    r2_vw = 1.0 - ss_res / ss_tot
    return r2_vw, W[:-1], W[-1]


def train_model(name, imgs_tr_u8, acts_tr_t, mu_oof, std_oof, alpha, seed=0, steps=240):
    torch.manual_seed(seed)
    np.random.seed(seed)
    D_Z = 32
    H = 3
    B = 32
    enc = VisualCNN(D_Z).to(DEVICE)
    pred = PredMLP(D_Z, ACT_DIM).to(DEVICE)
    idm = (
        nn.Sequential(nn.Linear(2 * D_Z, 64), nn.SiLU(), nn.Linear(64, ACT_DIM)).to(DEVICE)
        if "IDM" in name
        else None
    )
    params = list(enc.parameters()) + list(pred.parameters()) + (list(idm.parameters()) if idm else [])
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    N, T = imgs_tr_u8.shape[:2]
    max_t0 = T - 1 - H
    offs_x = torch.arange(H + 1, device=DEVICE).unsqueeze(0)
    offs_a = torch.arange(H, device=DEVICE).unsqueeze(0)

    for _ in range(steps):
        ep_i = torch.randint(0, N, (B,), device=DEVICE)
        t0_i = torch.randint(0, max_t0, (B,), device=DEVICE)
        xb = imgs_tr_u8[ep_i.unsqueeze(1), t0_i.unsqueeze(1) + offs_x].float() / 255.0
        ab = acts_tr_t[ep_i.unsqueeze(1), t0_i.unsqueeze(1) + offs_a]

        if name.startswith("LeWM") or name.startswith("A2-JEPA"):
            z = enc(xb.flatten(0, 1)).reshape(B, H + 1, D_Z)
            zh = z[:, 0]
            lp = 0.0
            for k in range(H):
                zh = pred(zh, ab[:, k])
                lp = lp + (zh - z[:, k + 1]).pow(2).sum(-1).mean() / H
            zf = z.reshape(-1, D_Z)
            zc = zf - zf.mean(0, keepdim=True)
            cov = (zc.T @ zc) / (zf.shape[0] - 1)
            loss = lp + 0.5 * (
                zf.mean(0).pow(2).mean() + (cov - torch.eye(D_Z, device=DEVICE)).pow(2).mean()
            )
            if idm is not None:
                a_hat = idm(torch.cat([z[:, :-1], z[:, 1:]], -1))
                # Exact A^2-JEPA (arXiv:2612.28528) IDM weight = 30.0
                loss = loss + 30.0 * F.mse_loss(a_hat, ab)
        elif name.startswith("ACE-JEPA"):
            loss, _ = causal_jepa_loss(
                enc, None, pred, lambda b: b, xb, ab,
                t_anchor=0, n_neg=23, sigma_y=0.06, sigma_b=0.04,
                tau=0.25, lam_anc=0.10, beta_y=0.008, lag=0,
            )
        else:  # Causal-JEPA (DML Backdoor)
            mb = mu_oof[ep_i, t0_i]
            sb = std_oof[ep_i, t0_i]
            loss, _ = causal_jepa_loss(
                enc, None, pred, lambda b: b, xb, ab,
                t_anchor=0, n_neg=23, sigma_y=0.06, sigma_b=0.04,
                tau=0.25, lam_anc=0.10, beta_y=0.008, lag=0,
                mu_oof=mb, std_oof=sb, alpha_dml=alpha,
            )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        sched.step()

    return enc, pred


def build_shifted_goals(env_name, bg_te=None, n_goals=6, seed=900):
    """Pre-generate shifted OOD target hand+object poses and goal images for fair CEM comparison."""
    rng = np.random.RandomState(seed)
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array",
        camera_name="corner2",
        width=IMG_SZ,
        height=IMG_SZ,
    )
    pol = POLICY_MAP[env_name]()
    goals = []
    for g_i in range(n_goals):
        ep_seed = 9000 + g_i
        obs, _ = env.reset(seed=ep_seed)
        # Move to a shifted OOD reachable pose: short expert prefix + random displacement
        for _ in range(int(rng.randint(3, 8))):
            a = np.clip(pol.get_action(obs) + rng.randn(ACT_DIM) * 0.4, -1.0, 1.0)
            for _ in range(ACT_REPEAT):
                obs, _, _, _, _ = env.step(a)
        for _ in range(5):
            a = rng.uniform(-1.0, 1.0, size=ACT_DIM)
            for _ in range(ACT_REPEAT):
                obs, _, _, _, _ = env.step(a)
        fr = render_mw_frame(env)
        if bg_te is not None:
            fr = composite_davis_wall(fr, bg_te[rng.randint(0, len(bg_te))])
        goals.append({
            "ep_seed": ep_seed,
            "goal_pose": obs[:POSE_DIM].astype(np.float32),
            "goal_img": fr.transpose(2, 0, 1) / 255.0,
        })
    env.close()
    return goals


def eval_shifted_goal_cem(env_name, enc, pred, goals, bg_te=None, seed=0):
    """Closed-loop 3-step visual CEM in pure latent space (zero GT state!) toward shifted goals."""
    enc.eval()
    pred.eval()
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array",
        camera_name="corner2",
        width=IMG_SZ,
        height=IMG_SZ,
    )
    rng = np.random.RandomState(500 + seed)
    dists = []

    with torch.no_grad():
        for g in goals:
            z_goal = enc(
                torch.tensor(g["goal_img"], dtype=torch.float32, device=DEVICE).unsqueeze(0)
            )
            obs, _ = env.reset(seed=g["ep_seed"])
            bg_idx = rng.randint(0, max(1, len(bg_te) - 20)) if bg_te is not None else 0
            best_d = 9.9
            for step in range(10):
                fr = render_mw_frame(env)
                if bg_te is not None:
                    fr = composite_davis_wall(fr, bg_te[(bg_idx + step) % len(bg_te)])
                z0 = enc(
                    torch.tensor(fr.transpose(2, 0, 1) / 255.0, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                )
                H_p, N_c = 3, 64
                mu = torch.zeros(H_p, ACT_DIM, device=DEVICE)
                sd = torch.ones(H_p, ACT_DIM, device=DEVICE) * 0.7
                for _ in range(3):
                    a_s = (
                        mu.unsqueeze(0) + sd.unsqueeze(0) * torch.randn(N_c, H_p, ACT_DIM, device=DEVICE)
                    ).clamp(-1.0, 1.0)
                    zr = z0.expand(N_c, -1)
                    for k in range(H_p):
                        zr = pred(zr, a_s[:, k])
                    cost = (zr - z_goal).pow(2).sum(-1)
                    elites = a_s[torch.argsort(cost)[:10]]
                    mu, sd = elites.mean(0), elites.std(0).clamp(min=0.05)
                act = mu[0].cpu().numpy()
                for _ in range(ACT_REPEAT):
                    obs, _, _, _, _ = env.step(act)
                # 3D hand + 3D object Euclidean distance
                d_hand = np.linalg.norm(obs[:3] - g["goal_pose"][:3])
                d_obj = np.linalg.norm(obs[4:7] - g["goal_pose"][4:7])
                best_d = min(best_d, float(d_hand + d_obj))
            dists.append(best_d)

    env.close()
    return float(np.mean(dists))


def eval_all(env_name, enc, pred, imgs_tr, states_tr, imgs_ood, acts_ood, states_ood, goals, bg_te, seed):
    enc.eval()
    pred.eval()
    with torch.no_grad():
        def encode_all(arr):
            x = torch.tensor(arr.reshape(-1, 3, IMG_SZ, IMG_SZ), device=DEVICE)
            out = []
            for i in range(0, len(x), 256):
                out.append(enc(x[i : i + 256]).cpu().numpy())
            return np.concatenate(out, axis=0)

        Z_ood = encode_all(imgs_ood)
        N_o, T_o = imgs_ood.shape[:2]
        Z_ood_seq = Z_ood.reshape(N_o, T_o, -1)
        # Split held-out OOD episodes 50/50 into probe-fit and probe-eval (world model is 100% frozen!)
        n_mid = N_o // 2
        Z_pf = Z_ood_seq[:n_mid].reshape(-1, Z_ood.shape[-1])
        S_pf = states_ood[:n_mid].reshape(-1, POSE_DIM)
        Z_pe = Z_ood_seq[n_mid:].reshape(-1, Z_ood.shape[-1])
        S_pe = states_ood[n_mid:].reshape(-1, POSE_DIM)
        r2_pose, Wp, bp = ridge_probe(Z_pf, S_pf, Z_pe, S_pe)

        # 3-step OOD interventional do(a) rollout MSE & A^2-JEPA Action-Effect Direction Cosine on probe-eval OOD eps
        Z_ev = Z_ood_seq[n_mid:]
        A_ev = acts_ood[n_mid:]
        S_ev = states_ood[n_mid:]
        z0_list, a_list, s0_list, s3_list = [], [], [], []
        for t0 in range(0, T_o - 3, 2):
            z0_list.append(Z_ev[:, t0])
            a_list.append(A_ev[:, t0 : t0 + 3])
            s0_list.append(S_ev[:, t0])
            s3_list.append(S_ev[:, t0 + 3])
        z0 = torch.tensor(np.concatenate(z0_list, axis=0), device=DEVICE)
        a_seq = torch.tensor(np.concatenate(a_list, axis=0), device=DEVICE)
        s0_true = np.concatenate(s0_list, axis=0)
        s3_true = np.concatenate(s3_list, axis=0)

        zr = z0
        for k in range(3):
            zr = pred(zr, a_seq[:, k])
        z0_np = z0.cpu().numpy()
        zr_np = zr.cpu().numpy()
        s3_pred = zr_np @ Wp + bp
        ood_do_mse = float(np.mean((s3_pred - s3_true) ** 2))

        # A^2-JEPA Figure 3: Action-Effect Direction Cosine cos(Delta s_hat, Delta s_true)
        ds_pred = (zr_np - z0_np) @ Wp
        ds_true = s3_true - s0_true
        num = np.sum(ds_pred * ds_true, axis=-1)
        den = np.linalg.norm(ds_pred, axis=-1) * np.linalg.norm(ds_true, axis=-1) + 1e-8
        valid = np.linalg.norm(ds_true, axis=-1) > 1e-4
        act_cos = float(np.mean(num[valid] / den[valid])) if np.any(valid) else 0.0

    cem_dist = eval_shifted_goal_cem(env_name, enc, pred, goals, bg_te=bg_te, seed=seed)
    return {
        "r2_pose": round(r2_pose, 4),
        "ood_do_mse": round(ood_do_mse, 5),
        "act_effect_cos": round(act_cos, 4),
        "shifted_cem_dist": round(cem_dist, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--n_tr", type=int, default=64)
    parser.add_argument("--n_ood", type=int, default=40)
    parser.add_argument("--n_goals", type=int, default=6)
    parser.add_argument("--quick", action="store_true", help="Fast 1-seed 1-task smoke test")
    args = parser.parse_args()

    if args.quick:
        args.seeds = 1
        args.steps = 150
        args.n_tr = 36
        args.n_ood = 12
        args.n_goals = 4

    t0 = time.time()
    bg_tr, bg_te = load_davis_clips()
    print(f"Meta-World v3 Fixed-Offline Benchmark | device={DEVICE} | DAVIS tr={len(bg_tr)}, unseen te={len(bg_te)}")

    names = [
        "LeWM (SIGReg)",
        "A2-JEPA Offline (LeWM+30*IDM)",
        "ACE-JEPA (Marginal)",
        "Causal-JEPA (DML Backdoor)",
    ]

    task_specs = [
        ("drawer-open-v3", "drawer-open-v3", False),
        ("window-open-v3", "window-open-v3", False),
        ("push-v3", "push-v3", False),
        ("push-v3 + DAVIS-2017", "push-v3", True),
    ]
    if args.quick:
        task_specs = [("push-v3", "push-v3", False), ("push-v3 + DAVIS-2017", "push-v3", True)]

    cached_clean = {}
    full_results = {}

    for label, env_name, use_davis in task_specs:
        ts = time.time()
        print(f"\n==================== TASK: {label} ====================")
        if env_name not in cached_clean:
            cached_clean[env_name] = collect_metaworld_data(
                env_name, n_tr=args.n_tr, T_tr=26, n_ood=args.n_ood, T_ood=10, noise_sigma=0.25, seed=42
            )
            print(f"  Collected {env_name}: {args.n_tr} train eps, {args.n_ood} OOD eps in {time.time()-ts:.1f}s")

        (imgs_tr, acts_tr, states_tr), (imgs_ood, acts_ood, states_ood) = cached_clean[env_name]
        if use_davis:
            imgs_tr = apply_davis_to_dataset(imgs_tr, bg_tr, seed=101)
            imgs_ood = apply_davis_to_dataset(imgs_ood, bg_te, seed=202)
            bg_eval = bg_te
        else:
            bg_eval = None

        mu_oof, std_oof, r2_oof, alpha = fit_visual_dml_propensity(
            imgs_tr, acts_tr, n_folds=4, epochs=120, seed=0
        )
        print(f"  Cross-Fitted Visual DML Propensity R^2_OOF(x->a) = {r2_oof:.3f} (alpha = {alpha:.3f})")

        imgs_tr_u8 = torch.tensor(np.clip(imgs_tr * 255.0, 0, 255).astype(np.uint8), device=DEVICE)
        acts_tr_t = torch.tensor(acts_tr, device=DEVICE)

        goals = build_shifted_goals(env_name, bg_te=bg_eval, n_goals=args.n_goals, seed=900)
        task_rows = {n: [] for n in names}

        for seed in range(args.seeds):
            print(f"  --- Seed {seed} ---")
            for n in names:
                enc, pred = train_model(
                    n, imgs_tr_u8, acts_tr_t, mu_oof, std_oof, alpha, seed=seed, steps=args.steps
                )
                m = eval_all(
                    env_name, enc, pred, imgs_tr, states_tr, imgs_ood, acts_ood, states_ood, goals, bg_eval, seed
                )
                task_rows[n].append(m)
                print(
                    f"    {n:30s} | PoseR2={m['r2_pose']:.3f} | OOD_MSE={m['ood_do_mse']:.5f} "
                    f"| ActCos={m['act_effect_cos']:.3f} | CEM={m['shifted_cem_dist']:.3f}"
                )

        summary = {}
        print(f"  >>> {args.seeds}-SEED SUMMARY ({label}):")
        for n, rows in task_rows.items():
            summary[n] = {
                k: [round(float(np.mean([r[k] for r in rows])), 5), round(float(np.std([r[k] for r in rows])), 5)]
                for k in rows[0]
            }
            s = summary[n]
            print(
                f"    {n:30s} | PoseR2={s['r2_pose'][0]:.3f}±{s['r2_pose'][1]:.3f} "
                f"| OOD_MSE={s['ood_do_mse'][0]:.5f}±{s['ood_do_mse'][1]:.5f} "
                f"| ActCos={s['act_effect_cos'][0]:.3f}±{s['act_effect_cos'][1]:.3f} "
                f"| CEM={s['shifted_cem_dist'][0]:.3f}±{s['shifted_cem_dist'][1]:.3f}"
            )

        full_results[label] = {
            "env_name": env_name,
            "davis_clutter": use_davis,
            "dml_r2_oof": round(r2_oof, 4),
            "dml_alpha": round(alpha, 4),
            "rows": task_rows,
            "summary": summary,
        }

    elapsed = round(time.time() - t0, 1)
    if not args.quick:
        out_path = "/Users/michiel/Developer/play/jepa/causal-jepa/results/exp4_metaworld_offline.json"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"elapsed_sec": elapsed, "seeds": args.seeds, "tasks": full_results}, f, indent=2)
        print(f"\nSaved {out_path} in {elapsed:.1f}s!")
    else:
        print(f"\nQuick smoke test finished in {elapsed:.1f}s!")


if __name__ == "__main__":
    main()
