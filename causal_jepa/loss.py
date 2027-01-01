"""
Causal-JEPA (Unified Magnum Opus):
One minimal, decoder-free, reward-free, EMA-free PyTorch objective unifying four
strictly orthogonal axes of causal world modeling:

  Axis 1 (BACE):        Strictly memoryless, action-free observation targets y_{t+k}
                        + 1-line Residual Belief b_t = [y_t, GRU(y_{0:t}, a_{0:t-1})].
  Axis 2 (Backdoor-I):  Cross-fitted DML propensity-matched counterfactual negatives
                        with Bernoulli shrinkage alpha = clip(R^2_OOF(x -> a), 0, 1)
                        + optional lagged contrast (k >= lag) for transient action-shake.
  Axis 3 (DACE):        M-particle distributional readout scored by Additive Coordinate-wise
                        Smooth CRPS (V-statistic) + zero-floor WTA positive anchor
                        (strictly proper on deterministic empirical particle measures;
                        reduces smoothly to deterministic MSE when M == 1).
  Axis 4 (H-ACE + Q):   Shared-encoder multi-timescale macro-action counterfactual loss
                        + 10-line non-saturating Max-ReLU Quasimetric Head (MRN / IQE-inspired)
                        for non-convex long-horizon geodesic planning.
"""

from __future__ import annotations

import contextlib
import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@contextlib.contextmanager
def freeze_params(*modules: nn.Module):
    """Temporarily freeze module parameters while keeping input gradients flowing."""
    saved = []
    for mod in modules:
        if mod is None or not isinstance(mod, nn.Module):
            continue
        for p in mod.parameters():
            saved.append((p, p.requires_grad))
            p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in saved:
            p.requires_grad_(flag)


def smooth_energy_score(
    particles: torch.Tensor, target: torch.Tensor, eps: float = 1e-4, additive: bool = True
) -> torch.Tensor:
    """
    Strictly Proper V-Statistic Distributional Scoring Rule on Empirical Particle Sets:
      - When M == 1: exact squared Euclidean distance ||p^(1) - y||^2
        (recovers exact quadratic ACE-JEPA / BACE-JEPA distractor cancellation).
      - When M > 1 and additive=True (default — Coordinate-wise Smooth CRPS V-statistic):
          sum_d [ (1/M) sum_m |p^(m)_d - y_d|_eps - 1/(2M^2) sum_{m,m'} |p^(m)_d - p^(m')_d|_eps ]
        Strictly proper on deterministic M-particle empirical measures Q_M = (1/M) sum_m delta_{p^(m)}
        for every marginal distribution (no U-statistic (-c,+c) degeneracy!) AND additively
        separable across coordinates -> algebraically exact per-sample distractor cancellation.
      - When M > 1 and additive=False (Joint Euclidean Energy Score V-statistic).

    Args:
        particles: (..., M, D)
        target:    (..., D)
    Returns:
        scores:    (...,)
    """
    M, D = particles.shape[-2], particles.shape[-1]
    if M == 1:
        return (particles.squeeze(-2) - target).pow(2).sum(-1)

    if additive:
        t1 = torch.sqrt((particles - target.unsqueeze(-2)).pow(2) + eps * eps).mean(-2)  # (..., D)
        diff = particles.unsqueeze(-2) - particles.unsqueeze(-3)  # (..., M, M, D)
        dist = torch.sqrt(diff.pow(2) + eps * eps)
        t2 = dist.sum(dim=(-3, -2)) / (2.0 * M * M)  # exact V-statistic (strictly proper on Q_M!)
        return (t1 - t2).sum(-1)

    t1 = torch.sqrt((particles - target.unsqueeze(-2)).pow(2).sum(-1) + eps * eps).mean(-1)
    flat = particles.reshape(-1, M, D)
    n2 = flat.pow(2).sum(-1, keepdim=True)
    sq = (n2 + n2.transpose(-1, -2) - 2.0 * torch.bmm(flat, flat.transpose(-1, -2))).clamp(min=0.0)
    dist = torch.sqrt(sq + eps * eps)
    t2 = (dist.sum(dim=(-1, -2)) / (2.0 * M * M)).reshape(particles.shape[:-2])
    return t1 - t2


def sample_propensity_negatives(
    a0: torch.Tensor,
    n_neg: int,
    mu_oof: Optional[torch.Tensor] = None,
    std_oof: Optional[torch.Tensor] = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """
    Cross-fitted DML propensity-matched negatives with automatic shrinkage alpha in [0, 1].
      - alpha == 0.0 (or mu_oof is None): pure in-batch marginal shuffling p(a).
      - alpha == 1.0: pure backdoor propensity-matched residual shuffling
                      a^-_j = mu_oof(x_0) + std_oof(x_0) * r_j.
      - alpha = clip(R^2_OOF(x -> a), 0, 1): Bernoulli mixture between marginal and
        backdoor propensity negatives, guaranteeing zero propensity-overfitting degradation!

    Args:
        a0:      (B, A) true anchor actions
        n_neg:   number of counterfactual negatives K
        mu_oof:  (B, A) out-of-fold predicted action mean E[a_0 | x_0]
        std_oof: (B, A) out-of-fold predicted action std  Std[a_0 | x_0]
        alpha:   shrinkage weight in [0, 1]
    Returns:
        a0_all:  (B, 1 + K, A) where index 0 is the true action a0
    """
    B = a0.shape[0]
    offset = torch.randint(1, B, (B, n_neg), device=a0.device)
    neg_idx = (torch.arange(B, device=a0.device)[:, None] + offset) % B
    a_marg = a0[neg_idx]  # (B, K, A)

    if mu_oof is None or std_oof is None or alpha <= 0.0:
        return torch.cat([a0.unsqueeze(1), a_marg], dim=1)

    with torch.no_grad():
        std_safe = std_oof.clamp(min=1e-3)
        res = (a0 - mu_oof) / std_safe
        a_prop = mu_oof.unsqueeze(1) + std_safe.unsqueeze(1) * res[neg_idx]
        # Exact Bernoulli mixture (1 - alpha) * p(a) + alpha * q_OOF(a | x_0)
        # (never convex linear interpolation, which biases the conditional mean!)
        if alpha >= 0.999:
            a_neg = a_prop
        else:
            use_prop = torch.rand(B, n_neg, 1, device=a0.device) < alpha
            a_neg = torch.where(use_prop, a_prop, a_marg)
    return torch.cat([a0.unsqueeze(1), a_neg], dim=1)


def causal_jepa_loss(
    obs_enc: nn.Module,
    belief_enc: Optional[nn.Module],
    dyn_pred: nn.Module,
    obs_readout: Callable[[torch.Tensor], torch.Tensor],
    x_seq: torch.Tensor,
    a_seq: torch.Tensor,
    t_anchor: int = 0,
    n_neg: int = 31,
    sigma_y: float = 0.08,
    sigma_b: float = 0.05,
    tau: float = 0.20,
    lam_anc: float = 0.15,
    beta_y: float = 0.01,
    beta_b: float = 0.005,
    lag: int = 0,
    mu_oof: Optional[torch.Tensor] = None,
    std_oof: Optional[torch.Tensor] = None,
    alpha_dml: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Unified Causal-JEPA core loss (Axes 1 + 2 + 3).

    Supports:
      - MDP mode (belief_enc=None, t_anchor=0) OR POMDP mode (Residual Belief b_t = [y_t, m_t]).
      - Deterministic (obs_readout returns (..., D_y) or (..., 1, D_y)) OR
        Distributional M-particle (obs_readout returns (..., M, D_y)).
      - Marginal negatives (alpha_dml=0) OR Cross-fitted DML Backdoor negatives (alpha_dml > 0).
      - Standard contrast (lag=0) OR Lagged causal contrast (lag=1, eliminates transient shake).

    Args:
        obs_enc:     Memoryless encoder x_t -> y_t (B*T, D_y). Strictly action-free!
        belief_enc:  Optional causal belief (y_{0:t}, a_{0:t-1}) -> b_t (B, D_b).
                     If None, b_t = y_t (reduces exactly to MDP mode).
        dyn_pred:    Belief transition (b, a) -> b_next.
        obs_readout: Readout b -> y_hat (..., D_y) or particle set (..., M, D_y).
        x_seq:       (B, T, ...) observation sequence where T = t_anchor + 1 + H.
        a_seq:       (B, T - 1, A) action sequence.
    """
    B, T = x_seq.shape[:2]
    H = T - 1 - t_anchor
    assert H >= 1 and lag < H, f"Need H >= 1 and lag < H, got H={H}, lag={lag}"

    # Axis 1: Strictly memoryless, action-free observation targets y_all
    y_all = obs_enc(x_seq.flatten(0, 1)).reshape(B, T, -1)
    D_y = y_all.shape[-1]
    if belief_enc is not None:
        b_t = belief_enc(y_all[:, : t_anchor + 1], a_seq[:, :t_anchor])
    else:
        b_t = y_all[:, t_anchor]
    D_b = b_t.shape[-1]

    y_fut = y_all[:, t_anchor + 1 :]  # (B, H, D_y)
    a_fut = a_seq[:, t_anchor:]       # (B, H, A)

    # Clean detached predictor input (prevents errors-in-variables confounding!)
    b_hat = b_t.detach()
    loss_pred = y_all.new_zeros(())
    for k in range(H):
        b_hat = dyn_pred(b_hat, a_fut[:, k])
        y_pred = obs_readout(b_hat)
        if y_pred.ndim == 2:
            y_pred = y_pred.unsqueeze(-2)  # (B, 1, D_y)
        loss_pred = loss_pred + smooth_energy_score(y_pred, y_fut[:, k].detach()).mean() / H

    # Axis 2: Cross-fitted DML Backdoor propensity negatives (strictly continuous at alpha_dml -> 0+!)
    # - When lag == 0: perturb all H steps (step 0 uses DML propensity mixture alpha_dml; steps 1..H-1 use marginal).
    # - When lag > 0:  perturb only step 0 (DML propensity mixture) and hold a_{1:H-1} fixed so transient
    #                  1-step action-caused distractors (da_{t+1+k} = C a_{t+k}) cancel at k >= lag.
    if lag == 0:
        offset = torch.randint(1, B, (B, n_neg), device=a_fut.device)
        neg_idx = (torch.arange(B, device=a_fut.device)[:, None] + offset) % B
        a_all_seq = torch.cat([a_fut.unsqueeze(1), a_fut[neg_idx]], dim=1)  # (B, 1+K, H, A)
        a_all_seq[:, :, 0] = sample_propensity_negatives(a_fut[:, 0], n_neg, mu_oof, std_oof, alpha=alpha_dml)
        perturb_all_steps = True
    else:
        a0_all = sample_propensity_negatives(a_fut[:, 0], n_neg, mu_oof, std_oof, alpha=alpha_dml)
        perturb_all_steps = False

    # Axis 3: Counterfactual Distributional Energy InfoNCE through frozen dynamics
    y_tilde = y_fut + sigma_y * torch.randn_like(y_fut)
    b_tilde = b_t + sigma_b * torch.randn_like(b_t)
    tgt = torch.zeros(B, dtype=torch.long, device=x_seq.device)

    readout_mod = obs_readout if isinstance(obs_readout, nn.Module) else None
    n_scored = H - lag
    with freeze_params(dyn_pred, readout_mod):
        b_r = b_tilde.unsqueeze(1).expand(B, 1 + n_neg, D_b)
        loss_cf = y_all.new_zeros(())
        loss_anc = y_all.new_zeros(())
        for k in range(H):
            if perturb_all_steps:
                ak = a_all_seq[:, :, k]
            else:
                ak = a0_all if k == 0 else a_fut[:, k : k + 1].expand(B, 1 + n_neg, -1)
            b_r = dyn_pred(b_r.reshape(B * (1 + n_neg), D_b), ak.reshape(B * (1 + n_neg), -1)).reshape(
                B, 1 + n_neg, D_b
            )
            if k >= lag:
                y_r = obs_readout(b_r)
                if y_r.ndim == 3:
                    y_r = y_r.unsqueeze(-2)  # (B, 1+K, 1, D_y)
                es = smooth_energy_score(y_r, y_tilde[:, k : k + 1])  # (B, 1+K)
                loss_cf = loss_cf + F.cross_entropy(-es / tau, tgt) / n_scored
                # Zero-floor WTA positive anchor (equals exact MSE when M == 1!)
                anc_k = (y_r[:, 0] - y_fut[:, k].unsqueeze(-2)).pow(2).sum(-1).min(dim=-1)[0].mean()
                loss_anc = loss_anc + anc_k / n_scored

    # Scale-free smooth self-gating Gaussian Information Bottleneck
    g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
    rate = beta_y * y_all.pow(2).sum(-1).mean() + beta_b * b_t.pow(2).sum(-1).mean()
    loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + g * rate

    return loss, {
        "loss": float(loss.detach()),
        "loss_pred": float(loss_pred.detach()),
        "loss_cf": float(loss_cf.detach()),
        "loss_anc": float(loss_anc.detach()),
        "gate": float(g.detach()),
    }


def macro_causal_jepa_loss(
    obs_enc: nn.Module,
    macro_pred: nn.Module,
    macro_act_enc: nn.Module,
    x_macro: torch.Tensor,
    a_chunks: torch.Tensor,
    n_neg: int = 31,
    sigma: float = 0.08,
    tau: float = 0.15,
    lam_anc: float = 0.05,
    beta: float = 0.008,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Axis 4 (H-ACE): Multi-timescale Macro-Counterfactual loss sharing obs_enc.
    Cancels BOTH fast and slow predictable distractors over macro-stride Delta >> 1.
    """
    B, M1 = x_macro.shape[:2]
    M = M1 - 1
    z_seq = obs_enc(x_macro.flatten(0, 1)).reshape(B, M1, -1)
    D = z_seq.shape[-1]
    w_seq = macro_act_enc(a_chunks.flatten(0, 1)).reshape(B, M, -1)  # bounded in [-1, 1]^d_w

    # Clean detached macro-predictor MSE
    z_hat = z_seq[:, 0].detach()
    loss_pred = z_seq.new_zeros(())
    for m in range(M):
        z_hat = macro_pred(z_hat, w_seq[:, m])
        loss_pred = loss_pred + (z_hat - z_seq[:, m + 1].detach()).pow(2).sum(-1).mean() / M

    # Macro-counterfactual InfoNCE through frozen macro_pred
    z_tilde = z_seq + sigma * torch.randn_like(z_seq)
    offset = torch.randint(1, B, (B, n_neg), device=w_seq.device)
    neg_idx = (torch.arange(B, device=w_seq.device)[:, None] + offset) % B
    w_all = torch.cat([w_seq.unsqueeze(1), w_seq[neg_idx]], dim=1)
    tgt = torch.zeros(B, dtype=torch.long, device=w_seq.device)

    with freeze_params(macro_pred):
        z_r = z_tilde[:, 0:1].expand(B, 1 + n_neg, D)
        loss_cf = z_seq.new_zeros(())
        loss_anc = z_seq.new_zeros(())
        for m in range(M):
            z_r = macro_pred(
                z_r.reshape(B * (1 + n_neg), D), w_all[:, :, m].reshape(B * (1 + n_neg), -1)
            ).reshape(B, 1 + n_neg, D)
            err = -(z_r - z_tilde[:, m + 1 : m + 2]).pow(2).sum(-1) / tau
            loss_cf = loss_cf + F.cross_entropy(err, tgt) / M
            loss_anc = loss_anc + (z_r[:, 0] - z_seq[:, m + 1]).pow(2).sum(-1).mean() / M

    g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + n_neg)))
    loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + (beta * g) * z_seq[:, 0].pow(2).sum(-1).mean()
    return loss, {
        "h_loss": float(loss.detach()),
        "h_loss_cf": float(loss_cf.detach()),
        "h_gate": float(g.detach()),
    }


class MaxReLUQuasimetricHead(nn.Module):
    """
    Axis 4b: 10-line Non-Saturating Max-ReLU Quasimetric Head (MRN / IQE-inspired)
      d(z1, z2) = mean_k max_m ReLU(u(z1)_{k,m} - u(z2)_{k,m})
    Satisfies exact identity d(z,z)=0, non-negativity, and triangle inequality
    d(a,c) <= d(a,b) + d(b,c) on detached Causal-JEPA latents.
    """

    def __init__(self, d_z: int, n_groups: int = 8, group_size: int = 16, hidden: int = 128):
        super().__init__()
        self.n_groups = n_groups
        self.group_size = group_size
        self.net = nn.Sequential(
            nn.Linear(d_z, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_groups * group_size),
        )

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        u1 = self.net(z1).reshape(*z1.shape[:-1], self.n_groups, self.group_size)
        u2 = self.net(z2).reshape(*z2.shape[:-1], self.n_groups, self.group_size)
        return F.relu(u1 - u2).max(dim=-1)[0].mean(dim=-1)


# Backwards-compatible alias
IntervalQuasimetricHead = MaxReLUQuasimetricHead


def iqe_reachability_loss(
    iqe: IntervalQuasimetricHead,
    z_src: torch.Tensor,
    z_next: torch.Tensor,
    z_rand_a: torch.Tensor,
    z_rand_b: torch.Tensor,
    step_cost: float,
    margin: float = 15.0,
    lam_loc: float = 150.0,
) -> torch.Tensor:
    """Non-saturating QRL/IQE reachability loss on detached offline latents."""
    loss_loc = F.relu(iqe(z_src, z_next) - step_cost).pow(2).mean()
    loss_push = F.softplus(margin - iqe(z_rand_a, z_rand_b)).mean()
    return lam_loc * loss_loc + loss_push
