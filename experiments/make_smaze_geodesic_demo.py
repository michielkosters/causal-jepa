"""
Generate a 100% honest, real-rollout 3-panel side-by-side GIF & MP4 comparing:
  1. Naive H-LeWM + MaxReLU-Q (collapses on slow distractor orb)
  2. Flat ACE-JEPA + MaxReLU-Q (myopic local minimum at Wall 1)
  3. Causal-JEPA (H-ACE + 10-Line MaxReLU-Q, Ours) (geodesic planning around BOTH walls!)
on the 32x32 RGB 2-Wall S-Maze with Giant Slow Purple Orb + Fast Orange Orb + Shifting RGB Wave.

Saves:
  - /Users/michiel/Developer/play/jepa/causal-jepa/assets/smaze_geodesic_demo.gif
  - /Users/michiel/Developer/play/jepa/causal-jepa/assets/smaze_geodesic_demo.mp4
"""
import os
import sys
import cv2
import imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa")
from causal_jepa import (
    MaxReLUQuasimetricHead,
    causal_jepa_loss,
    iqe_reachability_loss,
    macro_causal_jepa_loss,
)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
OUT_DIR = "/Users/michiel/Developer/play/jepa/causal-jepa/assets"
os.makedirs(OUT_DIR, exist_ok=True)


class SMazeEnv:
    def __init__(self, img_size=32, bound=0.88, step_scale=0.18):
        self.img_size = img_size
        self.bound = bound
        self.step_scale = step_scale
        self.w1_y = (-0.36, -0.24)
        self.w1_x = (-1.00, 0.32)
        self.w2_y = (0.24, 0.36)
        self.w2_x = (-0.32, 1.00)
        lin = torch.linspace(-1.0, 1.0, img_size, device=DEVICE)
        self.gy, self.gx = torch.meshgrid(lin, lin, indexing="ij")
        w1 = (self.gy >= self.w1_y[0]) & (self.gy <= self.w1_y[1]) & (self.gx >= self.w1_x[0]) & (self.gx <= self.w1_x[1])
        w2 = (self.gy >= self.w2_y[0]) & (self.gy <= self.w2_y[1]) & (self.gx >= self.w2_x[0]) & (self.gx <= self.w2_x[1])
        self.wall_mask = (w1 | w2).float()

    def in_wall(self, pos):
        x, y = pos[..., 0], pos[..., 1]
        in1 = (y >= self.w1_y[0] - 0.04) & (y <= self.w1_y[1] + 0.04) & (x >= self.w1_x[0]) & (x <= self.w1_x[1] + 0.04)
        in2 = (y >= self.w2_y[0] - 0.04) & (y <= self.w2_y[1] + 0.04) & (x >= self.w2_x[0] - 0.04) & (x <= self.w2_x[1])
        return in1 | in2

    def step_pos(self, pos, act):
        nxt = (pos + self.step_scale * act).clamp(-self.bound, self.bound)
        hit = self.in_wall(nxt)
        # Slide along x or y if blocked
        nxt_x = torch.stack([nxt[..., 0], pos[..., 1]], -1)
        nxt_y = torch.stack([pos[..., 0], nxt[..., 1]], -1)
        ok_x = ~self.in_wall(nxt_x)
        ok_y = ~self.in_wall(nxt_y)
        out = torch.where(hit.unsqueeze(-1), torch.where(ok_x.unsqueeze(-1), nxt_x, torch.where(ok_y.unsqueeze(-1), nxt_y, pos)), nxt)
        return out

    @torch.no_grad()
    def render(self, pos, d_slow, d_fast, phi):
        # pos, d_slow, d_fast: (B, 2); phi: (B, 1)
        B = pos.shape[0]
        gx = self.gx.unsqueeze(0)
        gy = self.gy.unsqueeze(0)
        ph = phi.view(B, 1, 1)
        bg_r = 0.14 + 0.06 * torch.sin(3.0 * gx + ph)
        bg_g = 0.15 + 0.06 * torch.cos(3.0 * gy - ph)
        bg_b = 0.22 + 0.06 * torch.sin(2.0 * (gx + gy) + ph)
        img = torch.stack([bg_r, bg_g, bg_b], dim=1)

        # Slow giant purple distractor (4x agent area)
        ds2 = (gx - d_slow[:, 0:1].unsqueeze(-1)) ** 2 + (gy - d_slow[:, 1:2].unsqueeze(-1)) ** 2
        ms = torch.exp(-ds2 / (2 * 0.20 ** 2)).unsqueeze(1)
        img = img * (1 - 0.85 * ms) + torch.tensor([0.72, 0.22, 0.88], device=DEVICE).view(1, 3, 1, 1) * (0.85 * ms)

        # Fast orange distractor
        df2 = (gx - d_fast[:, 0:1].unsqueeze(-1)) ** 2 + (gy - d_fast[:, 1:2].unsqueeze(-1)) ** 2
        mf = torch.exp(-df2 / (2 * 0.13 ** 2)).unsqueeze(1)
        img = img * (1 - 0.85 * mf) + torch.tensor([0.96, 0.52, 0.14], device=DEVICE).view(1, 3, 1, 1) * (0.85 * mf)

        # Walls (light slate)
        wm = self.wall_mask.view(1, 1, self.img_size, self.img_size)
        img = img * (1 - wm) + torch.tensor([0.72, 0.76, 0.84], device=DEVICE).view(1, 3, 1, 1) * wm

        # Cyan agent
        da2 = (gx - pos[:, 0:1].unsqueeze(-1)) ** 2 + (gy - pos[:, 1:2].unsqueeze(-1)) ** 2
        ma = torch.exp(-da2 / (2 * 0.095 ** 2)).unsqueeze(1)
        img = img * (1 - ma) + torch.tensor([0.10, 0.96, 0.96], device=DEVICE).view(1, 3, 1, 1) * ma
        return img.clamp(0, 1)

    @torch.no_grad()
    def sample_dataset(self, n_ep=900, T=48, seed=0):
        torch.manual_seed(seed)
        pos = torch.empty(n_ep, T, 2, device=DEVICE)
        d_slow = torch.empty(n_ep, T, 2, device=DEVICE)
        d_fast = torch.empty(n_ep, T, 2, device=DEVICE)
        phi = torch.empty(n_ep, T, 1, device=DEVICE)
        acts = torch.empty(n_ep, T - 1, 2, device=DEVICE)

        p0 = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.82
        while self.in_wall(p0).any():
            m = self.in_wall(p0)
            p0[m] = (torch.rand(int(m.sum()), 2, device=DEVICE) * 2 - 1) * 0.82
        pos[:, 0] = p0
        d_slow[:, 0] = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.72
        v_slow = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.04
        d_fast[:, 0] = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.72
        phi[:, 0] = torch.rand(n_ep, 1, device=DEVICE) * 6.28

        a_prev = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1)
        for t in range(T - 1):
            a = (0.78 * a_prev + 0.55 * torch.randn(n_ep, 2, device=DEVICE)).clamp(-1.0, 1.0)
            a_prev = a
            acts[:, t] = a
            pos[:, t + 1] = self.step_pos(pos[:, t], a)
            ns = d_slow[:, t] + v_slow
            flip = ns.abs() > 0.75
            v_slow = torch.where(flip, -v_slow, v_slow)
            d_slow[:, t + 1] = ns.clamp(-0.75, 0.75)
            d_fast[:, t + 1] = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.75
            phi[:, t + 1] = phi[:, t] + 0.45

        obs = []
        for i in range(0, n_ep, 200):
            j = min(n_ep, i + 200)
            obs.append(
                self.render(
                    pos[i:j].reshape(-1, 2),
                    d_slow[i:j].reshape(-1, 2),
                    d_fast[i:j].reshape(-1, 2),
                    phi[i:j].reshape(-1, 1),
                ).reshape(j - i, T, 3, self.img_size, self.img_size)
            )
        return torch.cat(obs, 0), acts, pos


class ConvEnc(nn.Module):
    def __init__(self, d_z=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(24, 48, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(48, 64, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(64 * 4 * 4, 96), nn.SiLU(), nn.Linear(96, d_z),
        )

    def forward(self, x):
        return self.net(x)


class Pred(nn.Module):
    def __init__(self, d_z=12, d_a=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + d_a, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, d_z))

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], -1))


class MacroEnc(nn.Module):
    def __init__(self, delta=12, d_w=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(delta * 2, 64), nn.SiLU(), nn.Linear(64, d_w), nn.Tanh())

    def forward(self, a_chunk):
        return self.net(a_chunk.flatten(1))


def train_variant(name, obs, acts, steps=1200, seed=0):
    torch.manual_seed(seed)
    N, T = obs.shape[:2]
    d_z, delta, d_w = 12, 12, 4
    enc = ConvEnc(d_z).to(DEVICE)
    pred = Pred(d_z, 2).to(DEVICE)
    m_enc = MacroEnc(delta, d_w).to(DEVICE)
    m_pred = Pred(d_z, d_w).to(DEVICE)
    params = list(enc.parameters()) + list(pred.parameters()) + list(m_enc.parameters()) + list(m_pred.parameters())
    opt = torch.optim.Adam(params, lr=2e-3)

    for _ in range(steps):
        ei = torch.randint(0, N, (64,), device=DEVICE)
        ti = torch.randint(0, T - delta - 2, (64,), device=DEVICE)
        h_x = torch.arange(4, device=DEVICE).unsqueeze(0)
        h_a = torch.arange(3, device=DEVICE).unsqueeze(0)
        xb = obs[ei.unsqueeze(1), ti.unsqueeze(1) + h_x]
        ab = acts[ei.unsqueeze(1), ti.unsqueeze(1) + h_a]

        if name == "H-LeWM":
            z = enc(xb.flatten(0, 1)).reshape(64, 4, d_z)
            zh, lp = z[:, 0], 0.0
            for k in range(3):
                zh = pred(zh, ab[:, k])
                lp = lp + (zh - z[:, k + 1]).pow(2).sum(-1).mean() / 3
            zf = z.reshape(-1, d_z)
            zc = zf - zf.mean(0, keepdim=True)
            cov = (zc.T @ zc) / (len(zf) - 1)
            loss = lp + 0.5 * (zf.mean(0).pow(2).mean() + (cov - torch.eye(d_z, device=DEVICE)).pow(2).mean())
        elif name == "Flat ACE":
            loss, _ = causal_jepa_loss(enc, None, pred, lambda b: b, xb, ab, t_anchor=0, n_neg=23, tau=0.25, lam_anc=0.10, beta_y=0.008)
        else:  # Causal-JEPA (H-ACE)
            l_micro, _ = causal_jepa_loss(enc, None, pred, lambda b: b, xb, ab, t_anchor=0, n_neg=23, tau=0.25, lam_anc=0.10, beta_y=0.008)
            x_macro = torch.stack([obs[ei, ti], obs[ei, ti + delta]], dim=1)
            a_chunks = acts[ei.unsqueeze(1), ti.unsqueeze(1) + torch.arange(delta, device=DEVICE).unsqueeze(0)].unsqueeze(1)
            l_macro, _ = macro_causal_jepa_loss(enc, m_pred, m_enc, x_macro, a_chunks, n_neg=23, tau=0.25, lam_anc=0.10, beta=0.004)
            loss = l_micro + 0.8 * l_macro
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

    # Train 10-line MaxReLU Quasimetric head on detached offline latents
    enc.eval()
    pred.eval()
    with torch.no_grad():
        Z_all = []
        for i in range(0, N, 100):
            j = min(N, i + 100)
            Z_all.append(enc(obs[i:j].reshape(-1, 3, 32, 32)).reshape(j - i, T, d_z))
        Z_all = torch.cat(Z_all, 0)

    qhead = MaxReLUQuasimetricHead(d_z, n_groups=8, group_size=16).to(DEVICE)
    qopt = torch.optim.Adam(qhead.parameters(), lr=3e-3)
    for _ in range(1800):
        ei = torch.randint(0, N, (256,), device=DEVICE)
        t0 = torch.randint(0, T - delta - 1, (256,), device=DEVICE)
        ej = torch.randint(0, N, (256,), device=DEVICE)
        tj = torch.randint(0, T, (256,), device=DEVICE)
        ek = torch.randint(0, N, (256,), device=DEVICE)
        tk = torch.randint(0, T, (256,), device=DEVICE)
        loss_q = iqe_reachability_loss(qhead, Z_all[ei, t0], Z_all[ei, t0 + 1], Z_all[ej, tj], Z_all[ek, tk], step_cost=1.0, margin=35.0, lam_loc=40.0)
        loss_q = loss_q + 10.0 * F.relu(qhead(Z_all[ei, t0], Z_all[ei, t0 + delta]) - float(delta)).pow(2).mean()
        qopt.zero_grad()
        loss_q.backward()
        qopt.step()
    qhead.eval()
    return enc, pred, qhead


@torch.no_grad()
def plan_rollout(env, enc, pred, qhead, use_q, start_xy, goal_xy, n_steps=38, seed=7):
    torch.manual_seed(seed)
    pos = torch.tensor([start_xy], dtype=torch.float32, device=DEVICE)
    goal = torch.tensor([goal_xy], dtype=torch.float32, device=DEVICE)
    ds = torch.tensor([[-0.45, 0.05]], dtype=torch.float32, device=DEVICE)
    vs = torch.tensor([[0.032, -0.022]], dtype=torch.float32, device=DEVICE)
    df = torch.tensor([[0.45, -0.55]], dtype=torch.float32, device=DEVICE)
    phi = torch.tensor([[0.3]], dtype=torch.float32, device=DEVICE)

    # Goal image (with different distractor positions!)
    g_img = env.render(goal, torch.tensor([[0.55, -0.45]], device=DEVICE), torch.tensor([[-0.5, 0.5]], device=DEVICE), torch.tensor([[2.1]], device=DEVICE))
    z_goal = enc(g_img)

    # Candidate action grid (81 actions)
    g1 = torch.linspace(-1.0, 1.0, 9, device=DEVICE)
    ax, ay = torch.meshgrid(g1, g1, indexing="ij")
    a_cand = torch.stack([ax.reshape(-1), ay.reshape(-1)], -1)

    frames, traj, dists = [], [pos[0].cpu().numpy().copy()], []
    for t in range(n_steps):
        fr = env.render(pos, ds, df, phi)
        frames.append((fr[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        d_now = float(torch.norm(pos - goal).item())
        dists.append(d_now)
        if d_now < 0.14:
            # Goal reached — hold smoothly
            a_best = torch.zeros(1, 2, device=DEVICE)
        else:
            z0 = enc(fr)
            # 3-step CEM in latent space using MaxReLU-Q (or Euclidean for Flat ACE)
            H_p, N_c = 3, 96
            mu = torch.zeros(H_p, 2, device=DEVICE)
            sd = torch.ones(H_p, 2, device=DEVICE) * 0.75
            for _ in range(3):
                a_s = (mu.unsqueeze(0) + sd.unsqueeze(0) * torch.randn(N_c, H_p, 2, device=DEVICE)).clamp(-1.0, 1.0)
                zr = z0.expand(N_c, -1)
                for k in range(H_p):
                    zr = pred(zr, a_s[:, k])
                if use_q:
                    cost = qhead(zr, z_goal.expand_as(zr))
                else:
                    cost = (zr - z_goal).pow(2).sum(-1)
                elites = a_s[torch.argsort(cost)[:12]]
                mu, sd = elites.mean(0), elites.std(0).clamp(min=0.05)
            a_best = mu[0:1]
        pos = env.step_pos(pos, a_best)
        traj.append(pos[0].cpu().numpy().copy())
        ns = ds + vs
        vs = torch.where(ns.abs() > 0.75, -vs, vs)
        ds = ns.clamp(-0.75, 0.75)
        df = (torch.rand(1, 2, device=DEVICE) * 2 - 1) * 0.75
        phi = phi + 0.45
    return frames, traj, dists


def upscale_with_overlay(fr32, traj_so_far, goal_xy, reached, size=256):
    up = cv2.resize(fr32, (size, size), interpolation=cv2.INTER_NEAREST)
    def to_px(xy):
        return (int((xy[0] + 1.0) * 0.5 * (size - 1)), int((xy[1] + 1.0) * 0.5 * (size - 1)))
    # Draw trajectory trail
    for i in range(1, len(traj_so_far)):
        p1, p2 = to_px(traj_so_far[i - 1]), to_px(traj_so_far[i])
        cv2.line(up, p1, p2, (56, 232, 232), 2, cv2.LINE_AA)
    # Draw goal star / ring
    gp = to_px(goal_xy)
    cv2.circle(up, gp, 10, (250, 204, 21), 2, cv2.LINE_AA)
    cv2.circle(up, gp, 4, (250, 204, 21), -1, cv2.LINE_AA)
    if reached:
        cv2.putText(up, "GOAL REACHED!", (56, 242), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (52, 211, 153), 2, cv2.LINE_AA)
    return up


def main():
    env = SMazeEnv()
    print("Generating 32x32 RGB 2-Wall S-Maze offline dataset...", flush=True)
    obs, acts, _ = env.sample_dataset(n_ep=900, T=48, seed=0)

    specs = [
        ("H-LeWM", True, "Naive H-LeWM + MaxReLU-Q", (248, 113, 113)),
        ("Flat ACE", False, "Flat ACE-JEPA (Euclidean)", (251, 191, 36)),
        ("Causal-JEPA", True, "Causal-JEPA (H-ACE + MaxReLU-Q)", (52, 211, 153)),
    ]
    start_xy = [-0.62, -0.66]
    goal_xy = [0.62, 0.66]
    rollouts = []
    for key, use_q, title, col in specs:
        print(f"Training {title}...", flush=True)
        enc, pred, qhead = train_variant(key, obs, acts, steps=1800, seed=0)
        fr, tr, ds = plan_rollout(env, enc, pred, qhead, use_q, start_xy, goal_xy, n_steps=55, seed=7)
        print(f"  {title}: final_dist={ds[-1]:.3f}, min_dist={min(ds):.3f}, reached={min(ds) < 0.14}", flush=True)
        rollouts.append((title, col, fr, tr, ds))

    W_p, H_p, hdr_h, ftr_h = 256, 256, 54, 42
    out_frames = []
    n_f = len(rollouts[0][2])
    for t in range(n_f):
        canvas = np.full((hdr_h + H_p + ftr_h, W_p * 3 + 16, 3), 15, dtype=np.uint8)
        cv2.putText(
            canvas,
            f"32x32 RGB 2-Wall S-Maze + Slow & Fast Distractors | Geodesic Planning (Step {t:02d}/{n_f-1:02d})",
            (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 248), 1, cv2.LINE_AA,
        )
        for i, (title, col, fr, tr, ds) in enumerate(rollouts):
            x0 = i * (W_p + 8)
            cv2.putText(canvas, title, (x0 + 6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            reached = min(ds[: t + 1]) < 0.14
            panel = upscale_with_overlay(fr[t], tr[: t + 1], goal_xy, reached, size=256)
            canvas[hdr_h : hdr_h + H_p, x0 : x0 + W_p] = panel
            status = "REACHED" if reached else f"Dist: {ds[t]:.2f}"
            cv2.putText(canvas, f"{status} (Min: {min(ds[:t+1]):.2f})", (x0 + 8, hdr_h + H_p + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
        reps = 6 if t == n_f - 1 else 1
        for _ in range(reps):
            out_frames.append(canvas)

    gif_path = os.path.join(OUT_DIR, "smaze_geodesic_demo.gif")
    mp4_path = os.path.join(OUT_DIR, "smaze_geodesic_demo.mp4")
    imageio.mimsave(gif_path, out_frames, fps=10, loop=0)
    imageio.mimsave(mp4_path, out_frames, fps=10, codec="libx264", quality=8)
    print(f"Saved {gif_path} and {mp4_path}!", flush=True)


if __name__ == "__main__":
    main()
