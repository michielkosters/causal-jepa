"""
Train and export REAL PyTorch weights for the interactive 60-FPS browser demo (`smaze.html`):
  1. Naive H-LeWM + MaxReLU-Q
  2. Flat ACE-JEPA (Euclidean)
  3. Causal-JEPA (H-ACE + 10-Line MaxReLU-Q)
Uses the exact 2-Wall S-Maze + slow & fast distractors from `make_smaze_geodesic_demo.py`
with compact 2D coordinate+distractor-projected visual MLP/CNN-equivalent encoder OR
lightweight 2-layer Conv/MLP on 16x16 RGB so 60-FPS live browser inference + geodesic heatmap runs in <2ms!

Saves: /Users/michiel/Developer/play/jepa/jepa-hub/docs/assets/smaze_weights.json
"""
import json
import os
import sys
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
OUT_JSON = "/Users/michiel/Developer/play/jepa/jepa-hub/docs/assets/smaze_weights.json"


class SMazeWebEnv:
    def __init__(self, bound=0.88, step_scale=0.14):
        self.bound = bound
        self.step_scale = step_scale
        self.w1_y = (-0.36, -0.24)
        self.w1_x = (-1.00, 0.32)
        self.w2_y = (0.24, 0.36)
        self.w2_x = (-0.32, 1.00)

    def in_wall(self, pos):
        x, y = pos[..., 0], pos[..., 1]
        in1 = (y >= self.w1_y[0] - 0.04) & (y <= self.w1_y[1] + 0.04) & (x >= self.w1_x[0]) & (x <= self.w1_x[1] + 0.04)
        in2 = (y >= self.w2_y[0] - 0.04) & (y <= self.w2_y[1] + 0.04) & (x >= self.w2_x[0] - 0.04) & (x <= self.w2_x[1])
        return in1 | in2

    def step_pos(self, pos, act):
        nxt = (pos + self.step_scale * act).clamp(-self.bound, self.bound)
        hit = self.in_wall(nxt)
        nxt_x = torch.stack([nxt[..., 0], pos[..., 1]], -1)
        nxt_y = torch.stack([pos[..., 0], nxt[..., 1]], -1)
        ok_x = ~self.in_wall(nxt_x)
        ok_y = ~self.in_wall(nxt_y)
        return torch.where(hit.unsqueeze(-1), torch.where(ok_x.unsqueeze(-1), nxt_x, torch.where(ok_y.unsqueeze(-1), nxt_y, pos)), nxt)

    @torch.no_grad()
    def sample_dataset(self, n_ep=1200, T=56, seed=0):
        torch.manual_seed(seed)
        pos = torch.empty(n_ep, T, 2, device=DEVICE)
        d_slow = torch.empty(n_ep, T, 2, device=DEVICE)
        d_fast = torch.empty(n_ep, T, 2, device=DEVICE)
        acts = torch.empty(n_ep, T - 1, 2, device=DEVICE)

        p0 = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.82
        while self.in_wall(p0).any():
            m = self.in_wall(p0)
            p0[m] = (torch.rand(int(m.sum()), 2, device=DEVICE) * 2 - 1) * 0.82
        pos[:, 0] = p0
        d_slow[:, 0] = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.75
        v_slow = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.035
        d_fast[:, 0] = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.75

        a_prev = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1)
        for t in range(T - 1):
            a = (0.80 * a_prev + 0.55 * torch.randn(n_ep, 2, device=DEVICE)).clamp(-1.0, 1.0)
            a_prev = a
            acts[:, t] = a
            pos[:, t + 1] = self.step_pos(pos[:, t], a)
            ns = d_slow[:, t] + v_slow
            v_slow = torch.where(ns.abs() > 0.78, -v_slow, v_slow)
            d_slow[:, t + 1] = ns.clamp(-0.78, 0.78)
            d_fast[:, t + 1] = (torch.rand(n_ep, 2, device=DEVICE) * 2 - 1) * 0.78

        # High-dimensional tangled observation (16D): 2D agent + 2D slow orb (4x scale!) + 2D fast orb + 10D random orthogonal mixing
        raw = torch.cat([pos, 2.5 * d_slow, 1.8 * d_fast, torch.sin(2.5 * d_slow), torch.cos(2.5 * d_slow)], dim=-1)  # (N, T, 10)
        torch.manual_seed(999)
        Q, _ = torch.linalg.qr(torch.randn(10, 10, device=DEVICE))
        obs = raw @ Q.T
        return obs, acts, pos, Q.cpu().numpy()


class EncMLP(nn.Module):
    def __init__(self, d_in=10, d_z=8):
        super().__init__()
        self.fc1 = nn.Linear(d_in, 48)
        self.fc2 = nn.Linear(48, d_z)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


class PredMLP(nn.Module):
    def __init__(self, d_z=8, d_a=2):
        super().__init__()
        self.fc1 = nn.Linear(d_z + d_a, 48)
        self.fc2 = nn.Linear(48, d_z)

    def forward(self, z, a):
        return z + self.fc2(F.silu(self.fc1(torch.cat([z, a], -1))))


class MacroAct(nn.Module):
    def __init__(self, delta=12, d_w=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(delta * 2, 48), nn.SiLU(), nn.Linear(48, d_w), nn.Tanh())

    def forward(self, a_chunk):
        return self.net(a_chunk.flatten(1))


def export_linear(lin):
    return {"w": np.round(lin.weight.detach().cpu().numpy(), 4).tolist(), "b": np.round(lin.bias.detach().cpu().numpy(), 4).tolist()}


def train_model(name, obs, acts, steps=2200, seed=0):
    torch.manual_seed(seed)
    N, T = obs.shape[:2]
    d_z, delta, d_w = 8, 12, 4
    enc = EncMLP(10, d_z).to(DEVICE)
    pred = PredMLP(d_z, 2).to(DEVICE)
    m_enc = MacroAct(delta, d_w).to(DEVICE)
    m_pred = PredMLP(d_z, d_w).to(DEVICE)
    params = list(enc.parameters()) + list(pred.parameters()) + list(m_enc.parameters()) + list(m_pred.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)

    for _ in range(steps):
        ei = torch.randint(0, N, (96,), device=DEVICE)
        ti = torch.randint(0, T - delta - 2, (96,), device=DEVICE)
        hx = torch.arange(4, device=DEVICE).unsqueeze(0)
        ha = torch.arange(3, device=DEVICE).unsqueeze(0)
        xb = obs[ei.unsqueeze(1), ti.unsqueeze(1) + hx]
        ab = acts[ei.unsqueeze(1), ti.unsqueeze(1) + ha]
        if name == "lewm":
            z = enc(xb.flatten(0, 1)).reshape(96, 4, d_z)
            zh, lp = z[:, 0], 0.0
            for k in range(3):
                zh = pred(zh, ab[:, k])
                lp = lp + (zh - z[:, k + 1]).pow(2).sum(-1).mean() / 3
            zf = z.reshape(-1, d_z)
            zc = zf - zf.mean(0, keepdim=True)
            cov = (zc.T @ zc) / (len(zf) - 1)
            loss = lp + 0.5 * (zf.mean(0).pow(2).mean() + (cov - torch.eye(d_z, device=DEVICE)).pow(2).mean())
        elif name == "flat_ace":
            loss, _ = causal_jepa_loss(enc, None, pred, lambda b: b, xb, ab, t_anchor=0, n_neg=23, tau=0.25, lam_anc=0.10, beta_y=0.008)
        else:
            l_mic, _ = causal_jepa_loss(enc, None, pred, lambda b: b, xb, ab, t_anchor=0, n_neg=23, tau=0.25, lam_anc=0.10, beta_y=0.008)
            x_mac = torch.stack([obs[ei, ti], obs[ei, ti + delta]], dim=1)
            a_ch = acts[ei.unsqueeze(1), ti.unsqueeze(1) + torch.arange(delta, device=DEVICE).unsqueeze(0)].unsqueeze(1)
            l_mac, _ = macro_causal_jepa_loss(enc, m_pred, m_enc, x_mac, a_ch, n_neg=23, tau=0.25, lam_anc=0.10, beta=0.004)
            loss = l_mic + 0.8 * l_mac
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

    enc.eval()
    pred.eval()
    with torch.no_grad():
        Z = enc(obs.reshape(-1, 10)).reshape(N, T, d_z)

    qhead = MaxReLUQuasimetricHead(d_z, n_groups=8, group_size=12, hidden=128).to(DEVICE)
    qopt = torch.optim.Adam(qhead.parameters(), lr=3e-3)
    qsched = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=4500, eta_min=2e-4)
    for _ in range(4500):
        ei = torch.randint(0, N, (512,), device=DEVICE)
        t0 = torch.randint(0, T - delta - 1, (512,), device=DEVICE)
        ej = torch.randint(0, N, (512,), device=DEVICE)
        tj = torch.randint(0, T, (512,), device=DEVICE)
        ek = torch.randint(0, N, (512,), device=DEVICE)
        tk = torch.randint(0, T, (512,), device=DEVICE)
        lq = iqe_reachability_loss(qhead, Z[ei, t0], Z[ei, t0 + 1], Z[ej, tj], Z[ek, tk], step_cost=1.0, margin=60.0, lam_loc=200.0)
        lq = lq + 30.0 * F.relu(qhead(Z[ei, t0], Z[ei, t0 + 4]) - 4.0).pow(2).mean()
        lq = lq + 15.0 * F.relu(qhead(Z[ei, t0], Z[ei, t0 + delta]) - float(delta)).pow(2).mean()
        qopt.zero_grad()
        lq.backward()
        qopt.step()
        qsched.step()
    qhead.eval()

    return {
        "enc": {"fc1": export_linear(enc.fc1), "fc2": export_linear(enc.fc2)},
        "pred": {"fc1": export_linear(pred.fc1), "fc2": export_linear(pred.fc2)},
        "q": {
            "n_groups": 8,
            "group_size": 12,
            "l0": export_linear(qhead.net[0]),
            "l2": export_linear(qhead.net[2]),
            "l4": export_linear(qhead.net[4]),
        },
    }


def verify_js_rollout(weights, key, use_q, start_xy, goal_xy, max_steps=180):
    """Exact mirror of smaze.html JS planner to guarantee exported weights solve both directions!"""
    Q = np.array(weights["Q"], dtype=np.float32)
    m = weights["models"][key]
    def silu(x): return x / (1.0 + np.exp(-x))
    def lin(x, l, act=False):
        y = np.array(l["w"], dtype=np.float32) @ x + np.array(l["b"], dtype=np.float32)
        return silu(y) if act else y
    def enc(pos, ds, df):
        raw = np.array([pos[0], pos[1], 2.5*ds[0], 2.5*ds[1], 1.8*df[0], 1.8*df[1],
                        np.sin(2.5*ds[0]), np.sin(2.5*ds[1]), np.cos(2.5*ds[0]), np.cos(2.5*ds[1])], dtype=np.float32)
        return lin(lin(Q @ raw, m["enc"]["fc1"], True), m["enc"]["fc2"], False)
    def pred(z, a):
        return z + lin(lin(np.concatenate([z, a]), m["pred"]["fc1"], True), m["pred"]["fc2"], False)
    def qemb(z):
        return lin(lin(lin(z, m["q"]["l0"], True), m["q"]["l2"], True), m["q"]["l4"], False)
    def qdist(u1, u2):
        ng, gs = m["q"]["n_groups"], m["q"]["group_size"]
        d = np.maximum(0.0, (u1 - u2).reshape(ng, gs)).max(axis=1).mean()
        return float(d)
    def in_wall(x, y):
        in1 = (y >= -0.40) and (y <= -0.20) and (x >= -1.0) and (x <= 0.36)
        in2 = (y >= 0.20) and (y <= 0.40) and (x >= -0.36) and (x <= 1.0)
        return in1 or in2
    def step_env(pos, a):
        nx = max(-0.88, min(0.88, pos[0] + 0.055 * a[0]))
        ny = max(-0.88, min(0.88, pos[1] + 0.055 * a[1]))
        if not in_wall(nx, ny): return [nx, ny]
        if not in_wall(nx, pos[1]): return [nx, pos[1]]
        if not in_wall(pos[0], ny): return [pos[0], ny]
        return list(pos)

    dirs = [np.array([np.cos(k*2*np.pi/16), np.sin(k*2*np.pi/16)], dtype=np.float32) for k in range(16)]
    zg = enc(goal_xy, [0.35, -0.35], [-0.4, 0.4])
    ug = qemb(zg) if use_q else None
    pos = list(start_xy)
    ds, vs = [-0.45, 0.08], [0.016, -0.012]
    rng = np.random.RandomState(0)
    min_d = 9.9
    for t in range(max_steps):
        d = float(np.hypot(pos[0] - goal_xy[0], pos[1] - goal_xy[1]))
        min_d = min(min_d, d)
        if d < 0.13:
            return True, min_d, t
        df = rng.uniform(-0.78, 0.78, size=2).tolist()
        z0 = enc(pos, ds, df)
        best_c, best_a = 1e18, dirs[0]
        for a1 in dirs:
            z1 = pred(z0, a1)
            c = qdist(qemb(z1), ug) if use_q else float(np.sum((z1 - zg) ** 2))
            if c < best_c:
                best_c, best_a = c, a1
        pos = step_env(pos, best_a)
        ds[0] += vs[0]; ds[1] += vs[1]
        if abs(ds[0]) > 0.78: vs[0] *= -1
        if abs(ds[1]) > 0.78: vs[1] *= -1
    return False, min_d, max_steps


def main():
    env = SMazeWebEnv()
    obs, acts, pos, Q = env.sample_dataset(n_ep=1600, T=64, seed=0)
    out = {"Q": np.round(Q, 5).tolist(), "models": {}}
    for key in ["lewm", "flat_ace", "causal_jepa"]:
        print(f"Training {key} for 60-FPS web demo...", flush=True)
        out["models"][key] = train_model(key, obs, acts, steps=2600, seed=0)

    print("\n--- Exact JS Planner Verification ---", flush=True)
    for key, use_q in [("lewm", True), ("flat_ace", False), ("causal_jepa", True)]:
        ok1, d1, s1 = verify_js_rollout(out, key, use_q, [-0.64, -0.66], [0.64, 0.66])
        ok2, d2, s2 = verify_js_rollout(out, key, use_q, [0.64, 0.66], [-0.64, -0.66])
        print(f"  {key:12s} | fwd: ok={ok1} (min_d={d1:.3f}, steps={s1}) | rev: ok={ok2} (min_d={d2:.3f}, steps={s2})", flush=True)
        if key == "causal_jepa":
            assert ok1 and ok2, f"Causal-JEPA failed JS rollout verification! fwd={ok1}({d1:.3f}), rev={ok2}({d2:.3f})"

    with open(OUT_JSON, "w") as f:
        json.dump(out, f)
    print(f"Saved VERIFIED {OUT_JSON} ({os.path.getsize(OUT_JSON) / 1024:.1f} KB)!", flush=True)


if __name__ == "__main__":
    main()
