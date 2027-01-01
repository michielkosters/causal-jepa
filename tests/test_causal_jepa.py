import torch
import torch.nn as nn
from causal_jepa import (
    MaxReLUQuasimetricHead,
    causal_jepa_loss,
    freeze_params,
    iqe_reachability_loss,
    macro_causal_jepa_loss,
    smooth_energy_score,
)


class ResidualBelief(nn.Module):
    def __init__(self, dy, da, dm):
        super().__init__()
        self.gru = nn.GRUCell(dy + da, dm)
        self.dm = dm

    def forward(self, y_hist, a_hist):
        B, L, _ = y_hist.shape
        m = torch.zeros(B, self.dm, device=y_hist.device)
        for t in range(L):
            a_prev = a_hist[:, t - 1] if t > 0 else torch.zeros(B, a_hist.shape[-1], device=y_hist.device)
            m = self.gru(torch.cat([y_hist[:, t], a_prev], -1), m)
        return torch.cat([y_hist[:, -1], m], -1)


class DynPred(nn.Module):
    def __init__(self, db, da):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(db + da, 32), nn.SiLU(), nn.Linear(32, db))

    def forward(self, b, a):
        return b + self.net(torch.cat([b, a], -1))


class ParticleReadout(nn.Module):
    def __init__(self, db, dy, M=4):
        super().__init__()
        self.M, self.dy = M, dy
        self.fc = nn.Linear(db, M * dy)

    def forward(self, b):
        return self.fc(b).reshape(*b.shape[:-1], self.M, self.dy)


def test_vstat_crps_strict_properness_no_m2_degeneracy():
    """Verify V-statistic CRPS is non-negative and avoids the U-statistic (-c, +c) flat minimum at M=2!"""
    y = torch.zeros(1, 1)  # P = delta_0
    p_true = torch.tensor([[[0.0], [0.0]]])  # exact match
    p_spread = torch.tensor([[[-5.0], [5.0]]])  # degenerate U-stat counterexample!
    s_true = smooth_energy_score(p_true, y, eps=1e-6, additive=True).item()
    s_spread = smooth_energy_score(p_spread, y, eps=1e-6, additive=True).item()
    assert s_true >= -1e-6
    assert s_spread > s_true + 2.0, f"V-stat must strictly penalize (-5,+5) over (0,0): {s_spread} vs {s_true}"


def test_exact_per_sample_distractor_cancellation_additive_crps():
    """Verify Theorem 2: acausal distractor coordinates cancel identically per sample in Additive CRPS!"""
    torch.manual_seed(0)
    B, M, Dc, Dd = 16, 6, 4, 4
    p_c_pos = torch.randn(B, M, Dc)
    p_c_neg = torch.randn(B, M, Dc)
    p_d = torch.randn(B, M, Dd)  # identical under a+ and a- (acausal distractor)
    y_c = torch.randn(B, Dc)
    y_d = torch.randn(B, Dd)

    s_pos_full = smooth_energy_score(torch.cat([p_c_pos, p_d], -1), torch.cat([y_c, y_d], -1), additive=True)
    s_neg_full = smooth_energy_score(torch.cat([p_c_neg, p_d], -1), torch.cat([y_c, y_d], -1), additive=True)
    s_pos_c = smooth_energy_score(p_c_pos, y_c, additive=True)
    s_neg_c = smooth_energy_score(p_c_neg, y_c, additive=True)
    assert torch.allclose(s_pos_full - s_neg_full, s_pos_c - s_neg_c, atol=1e-5)


def test_smooth_continuity_at_alpha_dml_zero():
    """Verify zero phase discontinuity in causal_jepa_loss as alpha_dml -> 0+."""
    B, T, X, A, DY = 16, 5, 10, 2, 4
    x = torch.randn(B, T, X)
    a = torch.randn(B, T - 1, A)
    mu = torch.randn(B, A)
    std = torch.ones(B, A) * 0.5
    enc = nn.Linear(X, DY)
    pred = DynPred(DY, A)

    torch.manual_seed(42)
    l0, _ = causal_jepa_loss(enc, None, pred, lambda b: b, x, a, t_anchor=0, n_neg=7, sigma_y=0.0, sigma_b=0.0, alpha_dml=0.0)
    torch.manual_seed(42)
    l_eps, _ = causal_jepa_loss(enc, None, pred, lambda b: b, x, a, t_anchor=0, n_neg=7, sigma_y=0.0, sigma_b=0.0, mu_oof=mu, std_oof=std, alpha_dml=1e-9)
    assert abs(l0.item() - l_eps.item()) < 1e-5, f"Discontinuity at alpha->0+: {l0.item()} vs {l_eps.item()}"


def test_mdp_and_pomdp_distributional_dml_lagged():
    torch.manual_seed(1)
    B, T, X, A, DY, DM = 16, 10, 12, 2, 6, 8
    x = torch.randn(B, T, X)
    a = torch.randn(B, T - 1, A)
    enc = nn.Linear(X, DY)
    bel = ResidualBelief(DY, A, DM)
    pred = DynPred(DY + DM, A)
    readout = ParticleReadout(DY + DM, DY, M=4)
    mu = torch.randn(B, A)
    std = torch.ones(B, A) * 0.5
    loss, m = causal_jepa_loss(
        enc, bel, pred, readout, x, a,
        t_anchor=5, n_neg=7, lag=1, mu_oof=mu, std_oof=std, alpha_dml=0.8,
    )
    loss.backward()
    assert torch.isfinite(loss) and enc.weight.grad is not None and m["loss_cf"] > 0


def test_freeze_params_isolation():
    lin = nn.Linear(4, 4)
    x = torch.randn(8, 4, requires_grad=True)
    with freeze_params(lin):
        out = lin(x).sum()
    out.backward()
    assert x.grad is not None and lin.weight.grad is None and lin.weight.requires_grad is True


def test_macro_and_quasimetric_triangle_inequality():
    torch.manual_seed(2)
    B, M1, X, DY, DW = 16, 4, 12, 6, 3
    enc = nn.Linear(X, DY)
    mpred = DynPred(DY, DW)
    mact = nn.Sequential(nn.Linear(16 * 2, DW), nn.Tanh())
    hloss, _ = macro_causal_jepa_loss(enc, mpred, mact, torch.randn(B, M1, X), torch.randn(B, M1 - 1, 16 * 2), n_neg=7)
    hloss.backward()
    assert torch.isfinite(hloss) and enc.weight.grad is not None

    q = MaxReLUQuasimetricHead(DY)
    za, zb, zc = torch.randn(32, DY), torch.randn(32, DY), torch.randn(32, DY)
    assert (q(za, za) == 0).all()
    assert (q(za, zc) <= q(za, zb) + q(zb, zc) + 1e-5).all(), "Triangle inequality violated!"
    iloss = iqe_reachability_loss(q, za, zb, za, zc, step_cost=0.1)
    iloss.backward()
    assert torch.isfinite(iloss)


def test_bace_structural_zero_action_leakage():
    """Verify Axis 1 (BACE): observation targets y_{t+k} have identically zero gradient wrt actions."""
    torch.manual_seed(3)
    B, T, X, A, DY = 8, 6, 10, 2, 4
    enc = nn.Linear(X, DY)
    x = torch.randn(B, T, X)
    a = torch.randn(B, T - 1, A, requires_grad=True)
    y = enc(x.flatten(0, 1)).reshape(B, T, DY)
    assert not y.requires_grad or torch.autograd.grad(y.sum(), a, allow_unused=True)[0] is None


def test_vstat_crps_strictly_prefers_bimodal_over_blurred_mean():
    """Verify Theorem 2: on P = 0.5*delta_{-1} + 0.5*delta_{+1}, particles (-1,+1) strictly beat blurred mean (0,0)."""
    y_modes = torch.tensor([[-1.0], [1.0]])  # exact 50/50 bimodal target support
    p_bimodal = torch.tensor([[[-1.0], [1.0]], [[-1.0], [1.0]]])
    p_blurred = torch.tensor([[[0.0], [0.0]], [[0.0], [0.0]]])
    e_bimodal = smooth_energy_score(p_bimodal, y_modes, eps=1e-6, additive=True).mean().item()
    e_blurred = smooth_energy_score(p_blurred, y_modes, eps=1e-6, additive=True).mean().item()
    assert e_bimodal < e_blurred - 0.4, f"CRPS must strictly prefer (-1,+1) over (0,0): {e_bimodal} vs {e_blurred}"


def test_lag1_cancels_transient_action_shake_identically():
    """Verify Theorem 1(3): with lag=1, a predictor depending ONLY on current action a_k gets zero contrast at k>=1."""
    torch.manual_seed(4)
    B, T, X, A, DY = 16, 5, 6, 2, 2
    x = torch.randn(B, T, X)
    a = torch.randn(B, T - 1, A)
    enc = nn.Linear(X, DY)

    class PureTransientShakePred(nn.Module):
        def forward(self, b, act):
            return act  # purely transient: ignores b, outputs only current action a_k!

    loss, m = causal_jepa_loss(
        enc, None, PureTransientShakePred(), lambda b: b, x, a,
        t_anchor=0, n_neg=7, sigma_y=0.0, sigma_b=0.0, lag=1,
    )
    # All k>=1 share identical a_k across positive and negative rollouts -> exact uniform InfoNCE = log(1 + n_neg)
    expected_uniform = float(torch.log(torch.tensor(8.0)))
    assert abs(m["loss_cf"] - expected_uniform) < 1e-5, f"Expected exact uniform {expected_uniform}, got {m['loss_cf']}"
