"""
Experiment 2 (Suite 2 — Magnum Opus): 32x32 RGB Visual Multi-Dilemma Gauntlet (3 Seeds, MPS)

ONE visually rich 32x32 RGB environment combining ALL 4 visual JEPA dilemmas simultaneously:
  1. 2-Wall S-Maze + Slow & Fast Giant Moving Visual Distractors (Axis 4: H-ACE + 10-line IQE):
       - Non-convex 2-wall S-Maze requiring geodesic planning around two horizontal barriers.
       - Huge slow-moving purple distractor orb (4x agent area, persistence 0.985)
         + fast shifting RGB background wave & fast orange orb.
  2. Opaque Occlusion Bridge + Hidden Episode-Constant Crosswind (Axis 1: BACE Belief):
       - Opaque bridge covering the middle S-Maze corridor (|x| <= 0.36, |y| <= 0.24),
         completely occluding the cyan agent right along the geodesic planning path.
       - Invisible episode-constant 2D crosswind w ~ U[-0.07, 0.07]^2.
  3. Closed-Loop Policy Confounding + Transient Camera-Shake Border Glare (Axis 2: Lagged DML):
       - Bright golden-yellow uncontrollable orb d_conf driving the offline policy
         a_t = pi(s_t, d_conf_t) + eps_t.
       - 1-pixel full-frame border glare (12% of pixels) flashing with zero-persistence
         d_act_{t+1} = clip(0.95 * a_t + 0.05 * noise, -1, 1).
  4. Stochastic Multimodal Risk-Sprint Regime (Axis 3: DACE M-particle Energy Score):
       - Risky sprint action (a_sprint > 0.45) stochastically splits the cyan agent
         laterally left/right by +-0.42 (50/50 equal-mean bimodal jump!) in addition to
         normal motion; safe actions (a_sprint <= 0.45) move deterministically.

Compares 4 matched-capacity CNN architectures across 3 seeds on Apple Silicon MPS:
  1. Naive H-LeWM + IQE
  2. ACE-JEPA (Flat, Marginal, M=1) + IQE
  3. BACE-JEPA (Belief, Marginal, M=1) + IQE
  4. Unified Causal-JEPA (BACE + Cross-Fitted DML + Lag=1 + DACE M=6 + H-ACE + 10-line IQE)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa")
from causal_jepa import (
    IntervalQuasimetricHead,
    causal_jepa_loss,
    iqe_reachability_loss,
    macro_causal_jepa_loss,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
ACT_DIM = 3  # (a_x, a_y, a_sprint)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 1. Vectorized 32x32 RGB 4-Dilemma S-Maze Visual Environment (MPS)
# ---------------------------------------------------------------------------
@dataclass
class VisualGauntletConfig:
    img_size: int = 32
    T: int = 24
    step_scale: float = 0.22
    wind_max: float = 0.085
    sprint_jump: float = 0.42
    sprint_thresh: float = 0.55
    bound: float = 0.88
    # Opaque occlusion bridge in the middle S-Maze corridor (no cross-wall wormhole!)
    occ_x_half: float = 0.36
    occ_y_half: float = 0.24
    # 2-Wall S-Maze horizontal barriers:
    # Wall 1: y in [-0.36, -0.24], x in [-1.0, +0.32] (right gap x > +0.32)
    # Wall 2: y in [+0.24, +0.36], x in [-0.32, +1.0] (left gap x < -0.32)
    w1_y: Tuple[float, float] = (-0.36, -0.24)
    w1_x: Tuple[float, float] = (-1.00, 0.32)
    w2_y: Tuple[float, float] = (0.24, 0.36)
    w2_x: Tuple[float, float] = (-0.32, 1.00)
    agent_r: float = 0.20
    dconf_r: float = 0.20
    dslow_r: float = 0.26
    dfast_r: float = 0.14


class VisualMultiDilemmaArena:
    def __init__(self, cfg: VisualGauntletConfig, device: torch.device = DEVICE):
        self.cfg = cfg
        self.device = device
        H = cfg.img_size
        coords = torch.linspace(-1.0, 1.0, H, device=device)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.gx = gx.view(1, 1, H, H)
        self.gy = gy.view(1, 1, H, H)

        w1 = (self.gy >= cfg.w1_y[0]) & (self.gy <= cfg.w1_y[1]) & (self.gx >= cfg.w1_x[0]) & (self.gx <= cfg.w1_x[1])
        w2 = (self.gy >= cfg.w2_y[0]) & (self.gy <= cfg.w2_y[1]) & (self.gx >= cfg.w2_x[0]) & (self.gx <= cfg.w2_x[1])
        self.wall_mask = w1 | w2
        self.occ_mask = (self.gx.abs() <= cfg.occ_x_half) & (self.gy.abs() <= cfg.occ_y_half)
        self.occ_tex = 0.34 + 0.05 * torch.sin(self.gx * 28.0)

        idx = torch.arange(H, device=device)
        by = (idx < 1) | (idx >= H - 1)
        bx = (idx < 1) | (idx >= H - 1)
        self.border_mask = (by[:, None] | bx[None, :]).view(1, 1, H, H)

    def is_occluded(self, s_pos: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return (s_pos[..., 0].abs() <= c.occ_x_half) & (s_pos[..., 1].abs() <= c.occ_y_half)

    def _resolve_wall(self, s_prev: torch.Tensor, s_new: torch.Tensor, x_rng, y_rng) -> torch.Tensor:
        x_lo, x_hi = x_rng
        y_lo, y_hi = y_rng
        in_x = (s_new[:, 0] >= x_lo) & (s_new[:, 0] <= x_hi)
        in_y = (s_new[:, 1] >= y_lo) & (s_new[:, 1] <= y_hi)
        hit = in_x & in_y
        if not hit.any():
            return s_new
        out = s_new.clone()
        prev_out_y = (s_prev[:, 1] < y_lo) | (s_prev[:, 1] > y_hi)
        push_y = hit & prev_out_y
        push_x = hit & (~prev_out_y)
        out[push_y, 1] = torch.where(
            s_prev[push_y, 1] < y_lo,
            torch.full_like(out[push_y, 1], y_lo - 1e-3),
            torch.full_like(out[push_y, 1], y_hi + 1e-3),
        )
        out[push_x, 0] = torch.where(
            s_prev[push_x, 0] < x_lo,
            torch.full_like(out[push_x, 0], x_lo - 1e-3),
            torch.full_like(out[push_x, 0], x_hi + 1e-3),
        )
        return out

    @torch.no_grad()
    def step_agent(
        self, s: torch.Tensor, a: torch.Tensor, w: torch.Tensor, noise_std: float = 0.005
    ) -> torch.Tensor:
        c = self.cfg
        a_xy = a[:, :2]
        a_sp = a[:, 2]
        risky = a_sp > c.sprint_thresh
        sign = torch.where(torch.rand_like(a_sp) < 0.5, torch.ones_like(a_sp), -torch.ones_like(a_sp))
        jump_x = torch.where(risky, sign * c.sprint_jump, torch.zeros_like(a_sp))
        delta = c.step_scale * a_xy + w + noise_std * torch.randn_like(s)
        delta = delta + torch.stack([jump_x, torch.zeros_like(jump_x)], dim=-1)

        cur = s
        for _ in range(6):
            nxt = (cur + delta / 6.0).clamp(-c.bound, c.bound)
            nxt = self._resolve_wall(cur, nxt, c.w1_x, c.w1_y)
            nxt = self._resolve_wall(cur, nxt, c.w2_x, c.w2_y)
            cur = nxt.clamp(-c.bound, c.bound)
        return cur

    @torch.no_grad()
    def sample_valid_pos(self, B: int) -> torch.Tensor:
        c = self.cfg
        pos = torch.empty(B, 2, device=self.device).uniform_(-0.82, 0.82)
        for _ in range(10):
            in_w1 = (pos[:, 1] >= c.w1_y[0] - 0.04) & (pos[:, 1] <= c.w1_y[1] + 0.04) & (pos[:, 0] >= c.w1_x[0]) & (pos[:, 0] <= c.w1_x[1] + 0.04)
            in_w2 = (pos[:, 1] >= c.w2_y[0] - 0.04) & (pos[:, 1] <= c.w2_y[1] + 0.04) & (pos[:, 0] >= c.w2_x[0] - 0.04) & (pos[:, 0] <= c.w2_x[1])
            bad = in_w1 | in_w2
            if not bad.any():
                break
            pos[bad] = torch.empty(int(bad.sum().item()), 2, device=self.device).uniform_(-0.82, 0.82)
        return pos

    @torch.no_grad()
    def render(
        self,
        s_pos: torch.Tensor,
        d_conf: torch.Tensor,
        d_slow: torch.Tensor,
        d_fast: torch.Tensor,
        d_act: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        """Render batch (B, T, ...) -> uint8 (B, T, 3, 32, 32)."""
        c = self.cfg
        B, T, _ = s_pos.shape
        H = c.img_size
        gx, gy = self.gx, self.gy

        # 1. Fast-shifting background wave
        ph = phi.view(B, T, 1, 1)
        r = 0.14 + 0.09 * torch.sin(2.6 * gx + ph)
        g = 0.16 + 0.09 * torch.cos(2.6 * gy - 0.9 * ph)
        b = 0.21 + 0.09 * torch.sin(2.1 * (gx + gy) + 0.7 * ph)

        # 2. Giant slow purple distractor orb (4x agent area)
        sx_d, sy_d = d_slow[:, :, 0:1].unsqueeze(-1), d_slow[:, :, 1:2].unsqueeze(-1)
        a_slow = torch.exp(-((gx - sx_d).pow(2) + (gy - sy_d).pow(2)) / (2.0 * (c.dslow_r * 0.62) ** 2))
        r = r * (1.0 - a_slow) + 0.72 * a_slow
        g = g * (1.0 - a_slow) + 0.20 * a_slow
        b = b * (1.0 - a_slow) + 0.92 * a_slow

        # 3. Fast orange distractor orb
        fx_d, fy_d = d_fast[:, :, 0:1].unsqueeze(-1), d_fast[:, :, 1:2].unsqueeze(-1)
        a_fast = torch.exp(-((gx - fx_d).pow(2) + (gy - fy_d).pow(2)) / (2.0 * (c.dfast_r * 0.62) ** 2))
        r = r * (1.0 - a_fast) + 0.95 * a_fast
        g = g * (1.0 - a_fast) + 0.45 * a_fast
        b = b * (1.0 - a_fast) + 0.12 * a_fast

        # 4. Policy-confounded golden-yellow orb (d_conf) — rendered under agent so it never hides agent
        cx_d, cy_d = d_conf[:, :, 0:1].unsqueeze(-1), d_conf[:, :, 1:2].unsqueeze(-1)
        a_conf = torch.exp(-((gx - cx_d).pow(2) + (gy - cy_d).pow(2)) / (2.0 * (c.dconf_r * 0.62) ** 2))
        r = r * (1.0 - a_conf) + 0.96 * a_conf
        g = g * (1.0 - a_conf) + 0.88 * a_conf
        b = b * (1.0 - a_conf) + 0.12 * a_conf

        # 5. Controllable cyan agent (s_pos) — on top of all distractors, strictly under opaque bridge!
        ax, ay = s_pos[:, :, 0:1].unsqueeze(-1), s_pos[:, :, 1:2].unsqueeze(-1)
        a_ag = torch.exp(-((gx - ax).pow(2) + (gy - ay).pow(2)) / (2.0 * (c.agent_r * 0.62) ** 2))
        r = r * (1.0 - a_ag) + 0.04 * a_ag
        g = g * (1.0 - a_ag) + 0.99 * a_ag
        b = b * (1.0 - a_ag) + 0.99 * a_ag

        # 6. 2-Wall S-Maze barriers
        wm = self.wall_mask.expand(B, T, H, H)
        r = torch.where(wm, torch.full_like(r, 0.36), r)
        g = torch.where(wm, torch.full_like(g, 0.40), g)
        b = torch.where(wm, torch.full_like(b, 0.48), b)

        # 7. Opaque occlusion bridge in middle corridor (completely hides cyan agent!)
        om = self.occ_mask.expand(B, T, H, H)
        ot = self.occ_tex.expand(B, T, H, H)
        r = torch.where(om, ot, r)
        g = torch.where(om, ot * 1.04, g)
        b = torch.where(om, ot * 1.12, b)

        # 8. Transient camera-shake 1-pixel border glare driven by d_act (zero persistence!)
        bm = self.border_mask.expand(B, T, H, H)
        gl_r = (0.50 + 0.16 * d_act[:, :, 0:1].unsqueeze(-1)).clamp(0.0, 1.0).expand(B, T, H, H)
        gl_g = (0.50 + 0.16 * d_act[:, :, 1:2].unsqueeze(-1)).clamp(0.0, 1.0).expand(B, T, H, H)
        gl_b = (0.50 + 0.16 * d_act[:, :, 2:3].unsqueeze(-1)).clamp(0.0, 1.0).expand(B, T, H, H)
        r = torch.where(bm, gl_r, r)
        g = torch.where(bm, gl_g, g)
        b = torch.where(bm, gl_b, b)

        img = torch.stack([r, g, b], dim=2).clamp(0.0, 1.0)
        return (img * 255.0).to(torch.uint8)

    @torch.no_grad()
    def generate_dataset(
        self, n_ep: int, T: Optional[int] = None, seed: int = 0, confounded: bool = True
    ) -> Dict[str, torch.Tensor]:
        set_seed(seed)
        c = self.cfg
        T = T or c.T
        dev = self.device

        w = torch.empty(n_ep, 2, device=dev).uniform_(-c.wind_max, c.wind_max)
        s_pos = torch.zeros(n_ep, T, 2, device=dev)
        d_conf = torch.zeros(n_ep, T, 2, device=dev)
        d_slow = torch.zeros(n_ep, T, 2, device=dev)
        d_fast = torch.zeros(n_ep, T, 2, device=dev)
        d_act = torch.zeros(n_ep, T, ACT_DIM, device=dev)
        phi = torch.zeros(n_ep, T, 1, device=dev)
        acts = torch.zeros(n_ep, T - 1, ACT_DIM, device=dev)

        s_pos[:, 0] = self.sample_valid_pos(n_ep)
        d_conf[:, 0] = (torch.randn(n_ep, 2, device=dev) * 0.45).clamp(-0.75, 0.75)
        d_slow[:, 0] = torch.empty(n_ep, 2, device=dev).uniform_(-0.75, 0.75)
        d_fast[:, 0] = torch.empty(n_ep, 2, device=dev).uniform_(-0.75, 0.75)
        phi[:, 0] = torch.empty(n_ep, 1, device=dev).uniform_(0.0, 2.0 * math.pi)

        v_slow = torch.randn(n_ep, 2, device=dev) * 0.035
        v_fast = torch.randn(n_ep, 2, device=dev) * 0.22

        for t in range(T - 1):
            if confounded:
                # Strongly confounded closed-loop behavioral policy with gentle centering
                a_xy = (-0.45 * s_pos[:, t] + 1.15 * d_conf[:, t] + 0.50 * torch.randn(n_ep, 2, device=dev)).clamp(-1.2, 1.2)
                a_sp = (0.75 * d_conf[:, t, 0:1] + 0.65 * torch.randn(n_ep, 1, device=dev)).clamp(-1.2, 1.2)
            else:
                # Unconfounded OOD interventional test policy
                a_xy = (-0.30 * s_pos[:, t] + 0.72 * torch.randn(n_ep, 2, device=dev)).clamp(-1.2, 1.2)
                a_sp = torch.empty(n_ep, 1, device=dev).uniform_(-1.0, 1.0)
            a_t = torch.cat([a_xy, a_sp], dim=-1)
            acts[:, t] = a_t

            # 1) Controllable S-Maze agent + hidden wind w + stochastic bimodal sprint
            s_pos[:, t + 1] = self.step_agent(s_pos[:, t], a_t, w)
            # 2) Confounded orb (zero-mean OU process)
            d_conf[:, t + 1] = (0.86 * d_conf[:, t] + 0.28 * torch.randn(n_ep, 2, device=dev)).clamp(-0.78, 0.78)
            # 3) Giant slow distractor orb (persistence 0.985)
            v_slow = 0.985 * v_slow + 0.008 * torch.randn_like(v_slow)
            ds_n = d_slow[:, t] + v_slow
            v_slow = torch.where(ds_n.abs() > 0.76, -v_slow, v_slow)
            d_slow[:, t + 1] = ds_n.clamp(-0.76, 0.76)
            # 4) Fast bouncing distractor + fast background wave
            v_fast = 0.65 * v_fast + 0.18 * torch.randn_like(v_fast)
            df_n = d_fast[:, t] + v_fast
            v_fast = torch.where(df_n.abs() > 0.78, -v_fast, v_fast)
            d_fast[:, t + 1] = df_n.clamp(-0.78, 0.78)
            phi[:, t + 1] = phi[:, t] + 0.45 + 0.05 * torch.randn(n_ep, 1, device=dev)
            # 5) Transient zero-persistence camera-shake glare
            d_act[:, t + 1] = (0.95 * a_t + 0.05 * torch.randn_like(a_t)).clamp(-1.0, 1.0)

        obs_chunks = []
        chunk = 250
        for i in range(0, n_ep, chunk):
            j = min(n_ep, i + chunk)
            obs_chunks.append(
                self.render(s_pos[i:j], d_conf[i:j], d_slow[i:j], d_fast[i:j], d_act[i:j], phi[i:j])
            )
        obs_u8 = torch.cat(obs_chunks, dim=0)
        occ = self.is_occluded(s_pos).float()
        return {
            "obs": obs_u8,
            "a": acts,
            "s_pos": s_pos,
            "w": w,
            "d_conf": d_conf,
            "d_slow": d_slow,
            "d_fast": d_fast,
            "d_act": d_act,
            "occ": occ,
        }


# ---------------------------------------------------------------------------
# 2. Matched-Capacity CNN Architectures + Cross-Fitted DML Propensity CNN
# ---------------------------------------------------------------------------
class ConvEncoder32(nn.Module):
    def __init__(self, d_y: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 96),
            nn.SiLU(),
            nn.Linear(96, d_y),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBelief(nn.Module):
    """Axis 1: 1-line Residual Belief b_t = [y_t, GRU(y_{0:t}, a_{0:t-1})]."""

    def __init__(self, d_y: int, d_a: int, d_m: int):
        super().__init__()
        self.gru = nn.GRU(d_y + d_a, d_m, batch_first=True)
        self.d_m = d_m

    def forward(self, y_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_hist.shape
        a_prev = torch.zeros(B, L, a_hist.shape[-1], device=y_hist.device, dtype=y_hist.dtype)
        if L > 1:
            a_prev[:, 1:] = a_hist[:, : L - 1]
        m_seq, _ = self.gru(torch.cat([y_hist, a_prev], dim=-1))
        return torch.cat([y_hist[:, -1], m_seq[:, -1]], dim=-1)

    def forward_seq(self, y_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        B, L, _ = y_seq.shape
        a_prev = torch.zeros(B, L, a_seq.shape[-1], device=y_seq.device, dtype=y_seq.dtype)
        if L > 1:
            a_prev[:, 1:] = a_seq[:, : L - 1]
        m_seq, _ = self.gru(torch.cat([y_seq, a_prev], dim=-1))
        return torch.cat([y_seq, m_seq], dim=-1)


class DynPred(nn.Module):
    def __init__(self, d_b: int, d_a: int, hid: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_b + d_a, hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.SiLU(),
            nn.Linear(hid, d_b),
        )

    def forward(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return b + self.net(torch.cat([b, a], dim=-1))


class ParticleReadout(nn.Module):
    def __init__(self, d_b: int, d_y: int, M: int = 1, hid: int = 96):
        super().__init__()
        self.M = M
        self.d_y = d_y
        self.net = nn.Sequential(
            nn.Linear(d_b, hid),
            nn.SiLU(),
            nn.Linear(hid, M * d_y),
        )

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        return self.net(b).reshape(*b.shape[:-1], self.M, self.d_y)


class MacroActEncoder(nn.Module):
    def __init__(self, in_dim: int, d_w: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, d_w),
            nn.Tanh(),
        )

    def forward(self, a_chunk: torch.Tensor) -> torch.Tensor:
        return self.net(a_chunk)


def fit_crossfitted_visual_propensity_all_t(
    obs_u8: torch.Tensor,
    acts: torch.Tensor,
    n_folds: int = 4,
    steps: int = 450,
    batch_size: int = 256,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Axis 2: 4-fold episode-level cross-fitted visual DML propensity q_OOF(a_t | x_t)."""
    set_seed(seed)
    N, Tm1, _ = acts.shape
    mu_oof = torch.zeros_like(acts)
    std_oof = torch.ones_like(acts)

    perm = torch.randperm(N, device=DEVICE)
    folds = torch.chunk(perm, n_folds)

    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = torch.cat([folds[j] for j in range(n_folds) if j != k])
        net = nn.Sequential(
            nn.Conv2d(3, 24, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 48, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(48, 64, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 96),
            nn.SiLU(),
            nn.Linear(96, 2 * ACT_DIM),
        ).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

        for _ in range(steps):
            ep_i = tr_idx[torch.randint(0, len(tr_idx), (batch_size,), device=DEVICE)]
            t_i = torch.randint(0, Tm1, (batch_size,), device=DEVICE)
            xb = obs_u8[ep_i, t_i].float() / 255.0
            ab = acts[ep_i, t_i]
            out = net(xb)
            mu = out[:, :ACT_DIM]
            log_s = out[:, ACT_DIM:].clamp(-3.0, 1.5)
            std = torch.exp(log_s)
            loss = (0.5 * ((ab - mu) / std).pow(2) + log_s).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            n_val = len(val_idx)
            for i in range(0, n_val, 100):
                j = min(n_val, i + 100)
                vi = val_idx[i:j]
                xv = obs_u8[vi, :Tm1].flatten(0, 1).float() / 255.0
                out_v = net(xv).reshape(j - i, Tm1, 2 * ACT_DIM)
                mu_oof[vi] = out_v[:, :, :ACT_DIM]
                std_oof[vi] = torch.exp(out_v[:, :, ACT_DIM:].clamp(-3.0, 1.5))

    ss_res = (acts - mu_oof).pow(2).sum().item()
    ss_tot = (acts - acts.mean(dim=(0, 1), keepdim=True)).pow(2).sum().item() + 1e-8
    r2_oof = 1.0 - ss_res / ss_tot
    alpha = 1.0 if r2_oof > 0.15 else max(0.0, r2_oof / 0.15)
    return mu_oof, std_oof, r2_oof, alpha


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    B, D = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / max(B - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    loss_cov = off.pow(2).sum() / D
    return 15.0 * loss_var + 1.0 * loss_cov


# ---------------------------------------------------------------------------
# 3. Ridge Probes (Double Precision CPU)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_ridge(X_tr: torch.Tensor, Y_tr: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    X = X_tr.detach().cpu().double()
    Y = Y_tr.detach().cpu().double()
    Xa = torch.cat([X, torch.ones(X.shape[0], 1, dtype=torch.double)], dim=1)
    reg = lam * torch.eye(Xa.shape[1], dtype=torch.double)
    reg[-1, -1] = 0.0
    return torch.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y)


@torch.no_grad()
def eval_ridge(X_te: torch.Tensor, Y_te: torch.Tensor, W: torch.Tensor) -> float:
    X = X_te.detach().cpu().double()
    Y = Y_te.detach().cpu().double()
    Xa = torch.cat([X, torch.ones(X.shape[0], 1, dtype=torch.double)], dim=1)
    pred = Xa @ W
    ss_res = (Y - pred).pow(2).sum().item()
    ss_tot = (Y - Y.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12
    return float(1.0 - ss_res / ss_tot)


@torch.no_grad()
def ridge_r2(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, lam: float = 1e-2) -> Tuple[float, torch.Tensor]:
    W = fit_ridge(X_tr, Y_tr, lam=lam)
    return eval_ridge(X_te, Y_te, W), W


# ---------------------------------------------------------------------------
# 4. 10-Line Non-Saturating IQE Training & Closed-Loop 2-Wall Visual Planning
# ---------------------------------------------------------------------------
def train_iqe_head(
    obs_enc: nn.Module,
    obs_u8: torch.Tensor,
    d_y: int,
    delta: int = 4,
    steps: int = 1200,
    batch_size: int = 512,
    seed: int = 0,
) -> IntervalQuasimetricHead:
    set_seed(seed)
    obs_enc.eval()
    N, T = obs_u8.shape[:2]
    ys = []
    with torch.no_grad():
        for i in range(0, N, 200):
            j = min(N, i + 200)
            xf = obs_u8[i:j].flatten(0, 1).float() / 255.0
            ys.append(obs_enc(xf).reshape(j - i, T, d_y))
    y_all = torch.cat(ys, dim=0)

    iqe = IntervalQuasimetricHead(d_y, n_groups=8, group_size=16, hidden=128).to(DEVICE)
    opt = torch.optim.Adam(iqe.parameters(), lr=3e-3)

    for _ in range(steps):
        ep1 = torch.randint(0, N, (batch_size,), device=DEVICE)
        t1 = torch.randint(0, T - 1, (batch_size,), device=DEVICE)
        z_src = y_all[ep1, t1]
        z_nxt = y_all[ep1, t1 + 1]

        ep_a = torch.randint(0, N, (batch_size,), device=DEVICE)
        t_a = torch.randint(0, T, (batch_size,), device=DEVICE)
        ep_b = torch.randint(0, N, (batch_size,), device=DEVICE)
        t_b = torch.randint(0, T, (batch_size,), device=DEVICE)

        loss = iqe_reachability_loss(
            iqe, z_src, z_nxt, y_all[ep_a, t_a], y_all[ep_b, t_b],
            step_cost=1.0, margin=35.0, lam_loc=40.0,
        )

        epm = torch.randint(0, N, (batch_size // 2,), device=DEVICE)
        tm = torch.randint(0, T - delta, (batch_size // 2,), device=DEVICE)
        loss_m = F.relu(iqe(y_all[epm, tm], y_all[epm, tm + delta]) - float(delta)).pow(2).mean()
        loss = loss + 10.0 * loss_m

        opt.zero_grad()
        loss.backward()
        opt.step()

    iqe.eval()
    return iqe


def step_agent_if_not_reached(arena, s_pos, a, w, reached):
    s_next = arena.step_agent(s_pos, a, w)
    return torch.where(reached.unsqueeze(-1), s_pos, s_next)


@torch.no_grad()
def eval_visual_smaze_planning(
    arena: VisualMultiDilemmaArena,
    obs_enc: nn.Module,
    belief_enc: Optional[ResidualBelief],
    dyn_pred: nn.Module,
    readout: ParticleReadout,
    iqe: IntervalQuasimetricHead,
    n_episodes: int = 32,
    max_steps: int = 60,
    H_plan: int = 5,
    n_cand: int = 96,
    cem_iters: int = 3,
    seed: int = 777,
) -> Dict[str, float]:
    """
    Closed-loop 2-Wall Visual S-Maze planning from bottom-left to top-right
    under unknown hidden crosswind, middle-corridor opaque occlusion bridge, and moving distractors!
    """
    set_seed(seed)
    c = arena.cfg
    dev = arena.device
    B = n_episodes

    s_pos = torch.stack([
        torch.empty(B, device=dev).uniform_(-0.75, -0.45),
        torch.empty(B, device=dev).uniform_(-0.75, -0.50),
    ], dim=-1)
    s_goal = torch.stack([
        torch.empty(B, device=dev).uniform_(0.45, 0.75),
        torch.empty(B, device=dev).uniform_(0.50, 0.75),
    ], dim=-1)

    w = torch.empty(B, 2, device=dev).uniform_(-c.wind_max, c.wind_max)
    d_conf = (torch.randn(B, 2, device=dev) * 0.45).clamp(-0.75, 0.75)
    d_slow = torch.empty(B, 2, device=dev).uniform_(-0.75, 0.75)
    d_fast = torch.empty(B, 2, device=dev).uniform_(-0.75, 0.75)
    d_act = torch.zeros(B, ACT_DIM, device=dev)
    phi = torch.empty(B, 1, device=dev).uniform_(0.0, 2.0 * math.pi)
    v_slow = torch.randn(B, 2, device=dev) * 0.035
    v_fast = torch.randn(B, 2, device=dev) * 0.22

    # Render goal image with INDEPENDENT random distractors!
    g_img = arena.render(
        s_goal.unsqueeze(1),
        torch.empty(B, 1, 2, device=dev).uniform_(-0.75, 0.75),
        torch.empty(B, 1, 2, device=dev).uniform_(-0.75, 0.75),
        torch.empty(B, 1, 2, device=dev).uniform_(-0.75, 0.75),
        torch.zeros(B, 1, ACT_DIM, device=dev),
        torch.empty(B, 1, 1, device=dev).uniform_(0.0, 2.0 * math.pi),
    )[:, 0].float() / 255.0
    y_goal = obs_enc(g_img)

    h_gru = torch.zeros(1, B, belief_enc.d_m, device=dev) if belief_enc is not None else None
    a_prev = torch.zeros(B, ACT_DIM, device=dev)
    reached = torch.zeros(B, dtype=torch.bool, device=dev)
    best_dist = (s_pos - s_goal).norm(dim=-1)

    for _ in range(max_steps):
        img = arena.render(
            s_pos.unsqueeze(1), d_conf.unsqueeze(1), d_slow.unsqueeze(1),
            d_fast.unsqueeze(1), d_act.unsqueeze(1), phi.unsqueeze(1)
        )[:, 0].float() / 255.0
        y_t = obs_enc(img)

        if belief_enc is not None:
            m_out, h_gru = belief_enc.gru(torch.cat([y_t, a_prev], dim=-1).unsqueeze(1), h_gru)
            b_t = torch.cat([y_t, m_out[:, 0]], dim=-1)
        else:
            b_t = y_t

        mu = torch.zeros(B, H_plan, 2, device=dev)
        std = torch.ones(B, H_plan, 2, device=dev) * 0.75
        for _ in range(cem_iters):
            a_xy_cand = (mu.unsqueeze(1) + std.unsqueeze(1) * torch.randn(B, n_cand, H_plan, 2, device=dev)).clamp(-1.0, 1.0)
            a_sp_cand = torch.zeros(B, n_cand, H_plan, 1, device=dev)
            a_cand = torch.cat([a_xy_cand, a_sp_cand], dim=-1)

            b_r = b_t.unsqueeze(1).expand(B, n_cand, -1).reshape(B * n_cand, -1)
            for k in range(H_plan):
                b_r = dyn_pred(b_r, a_cand[:, :, k].reshape(B * n_cand, ACT_DIM))
            y_end = readout(b_r).mean(dim=-2).reshape(B, n_cand, -1)
            dists = iqe(y_end, y_goal.unsqueeze(1).expand(B, n_cand, -1))

            elite_idx = torch.topk(dists, k=12, dim=1, largest=False).indices
            idx_exp = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(B, 12, H_plan, 2)
            elites = torch.gather(a_xy_cand, 1, idx_exp)
            mu = elites.mean(dim=1)
            std = elites.std(dim=1).clamp(min=0.12)

        a_exec = torch.cat([mu[:, 0].clamp(-1.0, 1.0), torch.zeros(B, 1, device=dev)], dim=-1)
        a_prev = a_exec

        s_pos = step_agent_if_not_reached(arena, s_pos, a_exec, w, reached)
        d_conf = (0.86 * d_conf + 0.28 * torch.randn(B, 2, device=dev)).clamp(-0.78, 0.78)
        v_slow = 0.985 * v_slow + 0.008 * torch.randn_like(v_slow)
        ds_n = d_slow + v_slow
        v_slow = torch.where(ds_n.abs() > 0.76, -v_slow, v_slow)
        d_slow = ds_n.clamp(-0.76, 0.76)
        v_fast = 0.65 * v_fast + 0.18 * torch.randn_like(v_fast)
        df_n = d_fast + v_fast
        v_fast = torch.where(df_n.abs() > 0.78, -v_fast, v_fast)
        d_fast = df_n.clamp(-0.78, 0.78)
        phi = phi + 0.45 + 0.05 * torch.randn(B, 1, device=dev)
        d_act = (0.95 * a_exec + 0.05 * torch.randn_like(a_exec)).clamp(-1.0, 1.0)

        dist = (s_pos - s_goal).norm(dim=-1)
        best_dist = torch.minimum(best_dist, dist)
        reached = reached | (dist < 0.25)

    return {
        "plan_success": round(float(reached.float().mean().item()) * 100.0, 1),
        "plan_best_dist": round(float(best_dist.mean().item()), 3),
    }


# ---------------------------------------------------------------------------
# 5. Model Training & Full 9-Metric Evaluation
# ---------------------------------------------------------------------------
def train_and_eval_model(
    name: str,
    cfg: dict,
    arena: VisualMultiDilemmaArena,
    d_tr: Dict[str, torch.Tensor],
    d_te: Dict[str, torch.Tensor],
    mu_oof_all: torch.Tensor,
    std_oof_all: torch.Tensor,
    alpha_dml: float,
    seed: int = 0,
    steps: int = 2000,
    batch_size: int = 96,
) -> Dict[str, float]:
    set_seed(seed)
    t0 = time.time()
    D_Y = 8
    D_M = 16
    use_belief = cfg["belief"]
    M = cfg["M"]
    lag = cfg["lag"]
    use_dml = cfg["dml"]
    use_hace = cfg["hace"]
    is_lewm = cfg.get("lewm", False)
    D_B = (D_Y + D_M) if use_belief else D_Y

    H = 4
    delta_macro = 4
    M_macro = 2

    obs_enc = ConvEncoder32(D_Y).to(DEVICE)
    belief_enc = ResidualBelief(D_Y, ACT_DIM, D_M).to(DEVICE) if use_belief else None
    dyn_pred = DynPred(D_B, ACT_DIM, hid=96).to(DEVICE)
    readout = ParticleReadout(D_B, D_Y, M=M, hid=96).to(DEVICE)

    params = list(obs_enc.parameters()) + list(dyn_pred.parameters()) + list(readout.parameters())
    if belief_enc is not None:
        params += list(belief_enc.parameters())

    macro_pred = None
    macro_act_enc = None
    if use_hace or is_lewm:
        chunk_steps = (delta_macro - 1) if lag > 0 else delta_macro
        macro_act_enc = MacroActEncoder(chunk_steps * ACT_DIM, d_w=12).to(DEVICE)
        macro_pred = DynPred(D_Y, 12, hid=96).to(DEVICE)
        params += list(macro_act_enc.parameters()) + list(macro_pred.parameters())

    opt = torch.optim.Adam(params, lr=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    obs_tr = d_tr["obs"]
    act_tr = d_tr["a"]
    a_res_tr = act_tr - mu_oof_all
    N, T = obs_tr.shape[:2]

    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=DEVICE)
        t_anc = int(torch.randint(8, 15, (1,)).item())
        xb = obs_tr[idx, : t_anc + 1 + H].float() / 255.0
        ab = act_tr[idx, : t_anc + H]

        if is_lewm:
            y_all = obs_enc(xb.flatten(0, 1)).reshape(batch_size, t_anc + 1 + H, D_Y)
            b_seq = belief_enc.forward_seq(y_all, ab)
            b_hat = b_seq[:, t_anc]
            loss_pred = y_all.new_zeros(())
            for k in range(H):
                b_hat = dyn_pred(b_hat, ab[:, t_anc + k])
                y_p = readout(b_hat).squeeze(-2)
                loss_pred = loss_pred + (b_hat - b_seq[:, t_anc + 1 + k]).pow(2).sum(-1).mean() / H
                loss_pred = loss_pred + (y_p - y_all[:, t_anc + 1 + k]).pow(2).sum(-1).mean() / H
            loss = loss_pred + 0.5 * sigreg_loss(b_seq.reshape(-1, D_B)) + 0.5 * sigreg_loss(y_all.reshape(-1, D_Y))

            t0_m = torch.randint(0, T - M_macro * delta_macro, (batch_size,), device=DEVICE)
            ts = t0_m[:, None] + torch.arange(M_macro + 1, device=DEVICE)[None, :] * delta_macro
            xm = obs_tr[idx[:, None], ts].float() / 255.0
            zm = obs_enc(xm.flatten(0, 1)).reshape(batch_size, M_macro + 1, D_Y)
            a_ch = []
            for m in range(M_macro):
                tc = t0_m[:, None] + m * delta_macro + torch.arange(delta_macro, device=DEVICE)[None, :]
                a_ch.append(act_tr[idx[:, None], tc].reshape(batch_size, -1))
            a_chunks = torch.stack(a_ch, dim=1)
            wm = macro_act_enc(a_chunks.flatten(0, 1)).reshape(batch_size, M_macro, -1)
            z_h = zm[:, 0]
            loss_m = y_all.new_zeros(())
            for m in range(M_macro):
                z_h = macro_pred(z_h, wm[:, m])
                loss_m = loss_m + (z_h - zm[:, m + 1]).pow(2).sum(-1).mean() / M_macro
            loss = loss + 0.5 * loss_m
        else:
            if use_belief:
                loss, _ = causal_jepa_loss(
                    obs_enc,
                    belief_enc,
                    dyn_pred,
                    readout,
                    xb,
                    ab,
                    t_anchor=t_anc,
                    n_neg=31,
                    sigma_y=0.05,
                    sigma_b=0.05,
                    tau=0.15 if M > 1 else 0.20,
                    lam_anc=0.12,
                    beta_y=0.010,
                    beta_b=0.004,
                    lag=lag,
                    mu_oof=mu_oof_all[idx, t_anc] if use_dml else None,
                    std_oof=std_oof_all[idx, t_anc] if use_dml else None,
                    alpha_dml=alpha_dml if use_dml else 0.0,
                )
            else:
                loss, _ = causal_jepa_loss(
                    obs_enc,
                    None,
                    dyn_pred,
                    readout,
                    xb[:, t_anc : t_anc + 1 + H],
                    ab[:, t_anc : t_anc + H],
                    t_anchor=0,
                    n_neg=31,
                    sigma_y=0.05,
                    sigma_b=0.05,
                    tau=0.15 if M > 1 else 0.20,
                    lam_anc=0.12,
                    beta_y=0.010,
                    beta_b=0.004,
                    lag=lag,
                    mu_oof=mu_oof_all[idx, t_anc] if use_dml else None,
                    std_oof=std_oof_all[idx, t_anc] if use_dml else None,
                    alpha_dml=alpha_dml if use_dml else 0.0,
                )

            if use_hace:
                chunk_steps = (delta_macro - 1) if lag > 0 else delta_macro
                a_src = a_res_tr if use_dml else act_tr
                t0_m = torch.randint(0, T - M_macro * delta_macro, (batch_size,), device=DEVICE)
                ts = t0_m[:, None] + torch.arange(M_macro + 1, device=DEVICE)[None, :] * delta_macro
                xm = obs_tr[idx[:, None], ts].float() / 255.0
                a_ch = []
                for m in range(M_macro):
                    tc = t0_m[:, None] + m * delta_macro + torch.arange(chunk_steps, device=DEVICE)[None, :]
                    a_ch.append(a_src[idx[:, None], tc].reshape(batch_size, -1))
                a_chunks = torch.stack(a_ch, dim=1)
                h_loss, _ = macro_causal_jepa_loss(
                    obs_enc,
                    macro_pred,
                    macro_act_enc,
                    xm,
                    a_chunks,
                    n_neg=31,
                    sigma=0.06,
                    tau=0.16,
                    lam_anc=0.08,
                    beta=0.008,
                )
                loss = loss + cfg.get("lam_hace", 0.5) * h_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        sched.step()

    # Train 10-line Non-Saturating IQE head on detached obs_enc latents
    iqe = train_iqe_head(obs_enc, d_tr["obs"], D_Y, delta=delta_macro, steps=1200, batch_size=512, seed=100 + seed)

    # Evaluate ALL pillars on held-out OOD unconfounded test set (50/50 split -> zero confounding bias!)
    obs_enc.eval()
    dyn_pred.eval()
    readout.eval()
    if belief_enc is not None:
        belief_enc.eval()

    eval_ts = list(range(10, 16))
    with torch.no_grad():
        def encode_seq(d: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
            n_e = d["obs"].shape[0]
            bs, ys = [], []
            for i in range(0, n_e, 128):
                j = min(n_e, i + 128)
                xf = d["obs"][i:j, :16].float() / 255.0
                af = d["a"][i:j, :15]
                y = obs_enc(xf.flatten(0, 1)).reshape(j - i, 16, D_Y)
                ys.append(y[:, eval_ts])
                if use_belief:
                    b_s = belief_enc.forward_seq(y, af)
                    bs.append(b_s[:, eval_ts])
                else:
                    bs.append(y[:, eval_ts])
            return torch.cat(bs, dim=0), torch.cat(ys, dim=0)

        B_te_s, Y_te_s = encode_seq(d_te)
        n_half = B_te_s.shape[0] // 2

        B_tr = B_te_s[:n_half].reshape(-1, D_B)
        Y_tr = Y_te_s[:n_half].reshape(-1, D_Y)
        B_te = B_te_s[n_half:].reshape(-1, D_B)
        Y_te = Y_te_s[n_half:].reshape(-1, D_Y)

        pos_tr = d_te["s_pos"][:n_half, eval_ts].reshape(-1, 2)
        pos_te = d_te["s_pos"][n_half:, eval_ts].reshape(-1, 2)
        occ_tr = d_te["occ"][:n_half, eval_ts].reshape(-1) > 0.5
        occ_te = d_te["occ"][n_half:, eval_ts].reshape(-1) > 0.5
        w_tr = d_te["w"][:n_half].unsqueeze(1).expand(-1, len(eval_ts), -1).reshape(-1, 2)
        w_te = d_te["w"][n_half:].unsqueeze(1).expand(-1, len(eval_ts), -1).reshape(-1, 2)
        dc_tr = d_te["d_conf"][:n_half, eval_ts].reshape(-1, 2)
        dc_te = d_te["d_conf"][n_half:, eval_ts].reshape(-1, 2)
        da_tr = d_te["d_act"][:n_half, eval_ts].reshape(-1, ACT_DIM)
        da_te = d_te["d_act"][n_half:, eval_ts].reshape(-1, ACT_DIM)
        ds_tr = d_te["d_slow"][:n_half, eval_ts].reshape(-1, 2)
        ds_te = d_te["d_slow"][n_half:, eval_ts].reshape(-1, 2)

        # Pillar 1: Visible Agent, Occluded Agent, Hidden Wind (probed from belief b_t)
        r2_pos_vis, W_pos = ridge_r2(B_tr, pos_tr, B_te[~occ_te], pos_te[~occ_te])
        r2_pos_occ_local = eval_ridge(B_te[occ_te], pos_te[occ_te], W_pos)
        # Global-variance occluded R^2 (same denominator scale as r2_pos_vis!)
        Xa_occ = torch.cat([B_te[occ_te].cpu().double(), torch.ones(int(occ_te.sum().item()), 1, dtype=torch.double)], dim=1)
        mse_occ = (pos_te[occ_te].cpu().double() - Xa_occ @ W_pos).pow(2).mean().item()
        var_all = (pos_te.cpu().double() - pos_te.cpu().double().mean(0, keepdim=True)).pow(2).mean().item() + 1e-12
        r2_pos_occ = float(1.0 - mse_occ / var_all)
        r2_wind, _ = ridge_r2(B_tr, w_tr, B_te, w_te)

        # Pillar 2: Visual Distractor Leakage probed on memoryless obs_enc y_t
        r2_dconf, _ = ridge_r2(Y_tr, dc_tr, Y_te, dc_te)
        r2_dact, _ = ridge_r2(Y_tr, da_tr, Y_te, da_te)
        r2_dslow, _ = ridge_r2(Y_tr, ds_tr, Y_te, ds_te)
        r2_dconf_b, _ = ridge_r2(B_tr, dc_tr, B_te, dc_te)
        r2_dslow_b, _ = ridge_r2(B_tr, ds_tr, B_te, ds_te)

        # Pillar 3: 1-Step AND H=4 Multimodal Off-Manifold Rate on agent's own lateral risk-sprint!
        # Fit linear decoder y_t -> s_pos on visible frames
        _, W_y_pos = ridge_r2(Y_tr[~occ_tr], pos_tr[~occ_tr], Y_te[~occ_te], pos_te[~occ_te])
        W_yp = W_y_pos[:-1].float().to(DEVICE)
        b_yp = W_y_pos[-1].float().to(DEVICE)

        # Select test anchors where agent is visible and centered in x (|x| < 0.35) so +-0.42 sprint stays inside bounds
        s0_all = d_te["s_pos"][n_half:, eval_ts[0]]  # (n_half, 2)
        b0_all = B_te_s[n_half:, 0]
        w0_all = d_te["w"][n_half:]
        valid_mm = (s0_all[:, 0].abs() < 0.38) & (d_te["occ"][n_half:, eval_ts[0]] < 0.5)
        if valid_mm.sum() < 16:
            valid_mm = d_te["occ"][n_half:, eval_ts[0]] < 0.5
        b_mm = b0_all[valid_mm]
        x0_mm = s0_all[valid_mm, 0:1]  # (K, 1)
        wx_mm = w0_all[valid_mm, 0:1]  # (K, 1)

        a_risk = torch.tensor([0.0, 0.0, 0.90], device=DEVICE).view(1, ACT_DIM).expand(b_mm.shape[0], ACT_DIM)
        a_coast = torch.zeros(b_mm.shape[0], ACT_DIM, device=DEVICE)

        # k=1 (1-step): expected branch centers are at x0 + wx +- 0.42 -> off-manifold if |x_pred - (x0 + wx)| < 0.21
        b1 = dyn_pred(b_mm, a_risk)
        p1 = readout(b1) @ W_yp + b_yp  # (K, M, 2)
        dx1 = (p1[:, :, 0] - (x0_mm + wx_mm)).abs()
        off_man_1 = float((dx1 < 0.21).float().mean().item())

        # k=4 (H=4): after 3 coast steps, expected branch centers are at x0 + 4*wx +- 0.42 -> off-manifold if |x_pred - (x0 + 4*wx)| < 0.21
        b_h = b1
        for _ in range(3):
            b_h = dyn_pred(b_h, a_coast)
        p4 = readout(b_h) @ W_yp + b_yp
        dx4 = (p4[:, :, 0] - (x0_mm + 4.0 * wx_mm).clamp(-0.85, 0.85)).abs()
        off_man_h4 = float((dx4 < 0.21).float().mean().item())

    # Pillar 4: Closed-Loop 2-Wall Visual S-Maze Planning with 10-line IQE head
    plan_res = eval_visual_smaze_planning(
        arena, obs_enc, belief_enc, dyn_pred, readout, iqe,
        n_episodes=40, max_steps=60, H_plan=5, n_cand=96, cem_iters=3, seed=700 + seed,
    )

    elapsed = time.time() - t0
    return {
        "r2_pos_vis": round(r2_pos_vis, 3),
        "r2_pos_occ": round(r2_pos_occ, 3),
        "r2_pos_occ_local": round(r2_pos_occ_local, 3),
        "r2_wind": round(r2_wind, 3),
        "r2_dconf": round(r2_dconf, 3),
        "r2_dact": round(r2_dact, 3),
        "r2_dslow": round(r2_dslow, 3),
        "r2_dconf_b": round(r2_dconf_b, 3),
        "r2_dslow_b": round(r2_dslow_b, 3),
        "off_manifold_1step": round(off_man_1, 3),
        "off_manifold_h4": round(off_man_h4, 3),
        "plan_success": plan_res["plan_success"],
        "plan_best_dist": plan_res["plan_best_dist"],
        "elapsed_sec": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--n_tr", type=int, default=2000)
    parser.add_argument("--n_te", type=int, default=500)
    parser.add_argument("--out", type=str, default="/Users/michiel/Developer/play/jepa/causal-jepa/results/exp2_visual_gauntlet.json")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_start = time.time()
    print(f"Running Suite 2 (32x32 RGB Visual Multi-Dilemma Gauntlet) on {DEVICE} | seeds={seeds} | steps={args.steps}", flush=True)

    arena = VisualMultiDilemmaArena(VisualGauntletConfig(), device=DEVICE)

    configs = {
        "Naive H-LeWM + IQE":               dict(belief=True,  M=1, lag=0, dml=False, hace=False, lewm=True),
        "ACE-JEPA (Flat, Marg, M=1) + IQE": dict(belief=False, M=1, lag=0, dml=False, hace=False),
        "BACE-JEPA (Belief, Marg, M=1)+IQE":dict(belief=True,  M=1, lag=0, dml=False, hace=False),
        "Unified Causal-JEPA":              dict(belief=True,  M=6, lag=1, dml=True,  hace=True, lam_hace=0.25),
    }

    all_res: Dict[str, List[Dict[str, float]]] = {k: [] for k in configs}
    dml_stats = []

    for seed in seeds:
        d_tr = arena.generate_dataset(args.n_tr, seed=100 + seed, confounded=True)
        d_te = arena.generate_dataset(args.n_te, seed=200 + seed, confounded=False)
        mu_oof_all, std_oof_all, r2_oof, alpha = fit_crossfitted_visual_propensity_all_t(
            d_tr["obs"], d_tr["a"], n_folds=4, steps=450, batch_size=256, seed=300 + seed
        )
        dml_stats.append({"seed": seed, "r2_oof": round(r2_oof, 3), "alpha": round(alpha, 3)})
        print(f"\n=== Seed {seed} | Visual DML Propensity R^2_OOF = {r2_oof:.3f} (alpha = {alpha:.3f}) ===", flush=True)

        for name, cfg in configs.items():
            m = train_and_eval_model(
                name, cfg, arena, d_tr, d_te, mu_oof_all, std_oof_all, alpha,
                seed=seed, steps=args.steps, batch_size=64,
            )
            all_res[name].append(m)
            print(
                f"  {name:34s} | vis={m['r2_pos_vis']:.3f} occ={m['r2_pos_occ']:.3f} wind={m['r2_wind']:.3f} | "
                f"dc={m['r2_dconf']:.3f} da={m['r2_dact']:.3f} ds={m['r2_dslow']:.3f} | "
                f"OM1={m['off_manifold_1step']:.3f} OM4={m['off_manifold_h4']:.3f} | "
                f"Plan={m['plan_success']:5.1f}% (d={m['plan_best_dist']:.2f}, {m['elapsed_sec']:.0f}s)",
                flush=True,
            )

    summary = {}
    print("\n================ SUMMARY (32x32 VISUAL MULTI-DILEMMA GAUNTLET) ================", flush=True)
    for name, rows in all_res.items():
        summary[name] = {
            k: [
                round(float(np.mean([r[k] for r in rows])), 3),
                round(float(np.std([r[k] for r in rows])), 3),
            ]
            for k in rows[0]
        }
        s = summary[name]
        print(
            f"{name:34s} | vis={s['r2_pos_vis'][0]:.3f} occ={s['r2_pos_occ'][0]:.3f} wind={s['r2_wind'][0]:.3f} | "
            f"dc={s['r2_dconf'][0]:.3f} da={s['r2_dact'][0]:.3f} ds={s['r2_dslow'][0]:.3f} | "
            f"OM1={s['off_manifold_1step'][0]:.3f} OM4={s['off_manifold_h4'][0]:.3f} | "
            f"Plan={s['plan_success'][0]:5.1f}%",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {
                "seeds": seeds,
                "steps": args.steps,
                "dml_stats": dml_stats,
                "rows": all_res,
                "summary": summary,
                "elapsed_sec": round(time.time() - t_start, 1),
            },
            f,
            indent=2,
        )
    print(f"\nSaved {args.out} in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
