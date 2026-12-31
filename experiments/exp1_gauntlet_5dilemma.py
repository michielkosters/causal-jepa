"""
Experiment 1 — The 5-Dilemma Vector Gauntlet & Leave-One-Out Ablation (3 Seeds)

ONE single POMDP environment combining ALL 5 JEPA dilemmas simultaneously:
  1. Partial Observability & Hidden Physics:
       - Hidden persistent wind/bias u in R^2 + intermittent 25% sensor blackouts.
  2. Policy Confounding (Type I):
       - Uncontrollable persistent confounder d_conf in R^2 driving the offline policy
         a_t = -0.35 * s_pos + 1.15 * d_conf + N(0, 0.45^2 I).
  3. Transient Action-Caused Distractor (Type IIa):
       - Zero-persistence camera-shake / glare d_act_{t+1} = 1.4 * a_t + 0.05 * zeta_t.
  4. Stochastic Multimodal Fork (Distributional Risk):
       - State dimension s_fork in R: when a_1 > 0.25, s_fork_{t+1} = +-1.1 (50/50 equal-mean);
         when a_1 <= 0.25, s_fork_{t+1} = 0.4 * s_fork_t + 0.35 * a_1 (deterministic safe).
  5. Slow Acausal Distractors:
       - d_slow in R^6 (high autocorrelation 0.985) mixed orthogonally with all causal + distractor vars.

Compares 7 matched-capacity models across 3 seeds (using causal_jepa.loss directly!):
  - RNN-LeWM (SIGReg baseline)
  - ACE-JEPA (Paper 1: memoryless, marginal, M=1, lag=0)
  - BACE-JEPA (Paper 2: belief, marginal, M=1, lag=0)
  - Causal-JEPA w/o Belief       (ablation: -Axis 1)
  - Causal-JEPA w/o Backdoor+Lag (ablation: -Axis 2)
  - Causal-JEPA w/o DACE (M=1)   (ablation: -Axis 3)
  - Unified Causal-JEPA (Ours: BACE + DML Backdoor + Lag=1 + DACE M=6)
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa")
from causal_jepa import causal_jepa_loss

OBS_DIM = 16  # [pos(2), fork(1), vis_flag(1), d_conf(2), d_act(2), d_slow(6), noise(2)] mixed by Q
ACT_DIM = 2


def generate_gauntlet_data(n_ep=2000, T=22, Q=None, seed=0):
    rng = np.random.RandomState(seed)
    if Q is None:
        Q, _ = np.linalg.qr(rng.randn(OBS_DIM, OBS_DIM))
        Q = Q.astype(np.float32)

    X = np.zeros((n_ep, T, OBS_DIM), dtype=np.float32)
    A = np.zeros((n_ep, T - 1, ACT_DIM), dtype=np.float32)
    S_pos = np.zeros((n_ep, T, 2), dtype=np.float32)
    S_fork = np.zeros((n_ep, T, 1), dtype=np.float32)
    U_hid = np.zeros((n_ep, T, 2), dtype=np.float32)
    D_conf = np.zeros((n_ep, T, 2), dtype=np.float32)
    D_act = np.zeros((n_ep, T, 2), dtype=np.float32)
    D_slow = np.zeros((n_ep, T, 6), dtype=np.float32)
    OCC = np.zeros((n_ep, T), dtype=np.float32)

    M_slow = np.linalg.qr(np.random.RandomState(77).randn(6, 6))[0] * 0.985
    M_conf = np.linalg.qr(np.random.RandomState(88).randn(2, 2))[0] * 0.95

    for ep in range(n_ep):
        pos = rng.uniform(-0.8, 0.8, size=2)
        fork = rng.uniform(-0.5, 0.5)
        u = rng.uniform(-0.35, 0.35, size=2)  # hidden persistent wind/drift!
        dc = rng.randn(2) * 0.8
        da = np.zeros(2)
        ds = rng.randn(6) * 1.2

        # 2-step blackout window at t=11..12 in 60% of episodes
        blk_start = rng.randint(10, 14) if rng.rand() < 0.6 else -10

        for t in range(T):
            in_blk = 1.0 if (blk_start <= t <= blk_start + 1) else 0.0
            vis = 1.0 - in_blk
            OCC[ep, t] = in_blk

            raw = np.concatenate([
                pos * vis,
                np.array([fork * vis, (vis - 0.5) * 0.8]),
                dc * 1.2,
                da * 1.2,
                ds * 1.4,
                rng.randn(2) * 0.1,
            ]).astype(np.float32)
            X[ep, t] = raw @ Q.T
            S_pos[ep, t] = pos
            S_fork[ep, t, 0] = fork
            U_hid[ep, t] = u
            D_conf[ep, t] = dc
            D_act[ep, t] = da
            D_slow[ep, t] = ds

            if t < T - 1:
                # Closed-loop policy strongly confounded by d_conf!
                act = np.clip(-0.35 * pos + 1.05 * dc + rng.randn(2) * 0.48, -1.5, 1.5).astype(np.float32)
                A[ep, t] = act

                # 1) Controllable pos + hidden wind u
                pos = np.clip(0.86 * pos + 0.32 * act + u, -2.0, 2.0)
                # 2) Persistent stochastic bimodal fork: when act[1] > 0.35, branches +-1.15;
                #    otherwise persists with 0.88 decay so stochastic outcomes persist across lag k>=1!
                if act[1] > 0.35:
                    sign = 1.0 if rng.rand() < 0.5 else -1.0
                    fork = sign * 1.15 + rng.randn() * 0.05
                else:
                    fork = np.clip(0.88 * fork + 0.25 * act[1] + rng.randn() * 0.04, -1.5, 1.5)
                # 3) Type I policy-confounded distractor (uncontrollable!)
                dc = M_conf @ dc + rng.randn(2) * 0.25
                # 4) Type IIa transient action-caused distractor (zero persistence!)
                da = 1.35 * act + rng.randn(2) * 0.05
                # 5) Slow predictable distractors
                ds = M_slow @ ds + rng.randn(6) * 0.15

    return dict(X=X, A=A, S_pos=S_pos, S_fork=S_fork, U_hid=U_hid, D_conf=D_conf, D_act=D_act, D_slow=D_slow, OCC=OCC, Q=Q)


def fit_crossfitted_propensity(X_t, A_t, t_anc, n_folds=4, epochs=180, device="cpu"):
    """Out-of-fold DML propensity prior q_OOF(a_0 | x_0) + automatic shrinkage alpha = max(0, R^2_OOF)."""
    N = X_t.shape[0]
    x0 = X_t[:, t_anc]
    a0 = A_t[:, t_anc]
    mu_oof = torch.zeros_like(a0)
    std_oof = torch.ones_like(a0)
    perm = torch.randperm(N, device=device)
    folds = torch.chunk(perm, n_folds)

    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = torch.cat([folds[j] for j in range(n_folds) if j != k])
        net = nn.Sequential(nn.Linear(OBS_DIM, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 2 * ACT_DIM)).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
        for _ in range(epochs):
            bi = tr_idx[torch.randint(0, len(tr_idx), (min(256, len(tr_idx)),), device=device)]
            out = net(x0[bi])
            mu, log_s = out[:, :ACT_DIM], out[:, ACT_DIM:].clamp(-3.0, 1.5)
            std = torch.exp(log_s)
            loss = (0.5 * ((a0[bi] - mu) / std).pow(2) + log_s).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            out_v = net(x0[val_idx])
            mu_oof[val_idx] = out_v[:, :ACT_DIM]
            std_oof[val_idx] = torch.exp(out_v[:, ACT_DIM:].clamp(-3.0, 1.5))

    ss_res = (a0 - mu_oof).pow(2).sum().item()
    ss_tot = (a0 - a0.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8
    r2_oof = 1.0 - ss_res / ss_tot
    # Full exact backdoor cancellation whenever confounding is statistically significant (R^2_OOF > 0.15)
    alpha = 1.0 if r2_oof > 0.15 else max(0.0, r2_oof / 0.15)
    return mu_oof, std_oof, r2_oof, alpha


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
        self.net = nn.Sequential(nn.Linear(db + da, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, db))

    def forward(self, b, a):
        return b + self.net(torch.cat([b, a], -1))


class ParticleReadout(nn.Module):
    def __init__(self, db, dy, M=1):
        super().__init__()
        self.M, self.dy = M, dy
        self.net = nn.Sequential(nn.Linear(db, 64), nn.SiLU(), nn.Linear(64, M * dy))

    def forward(self, b):
        return self.net(b).reshape(*b.shape[:-1], self.M, self.dy)


def ridge_r2(B_tr, Y_tr, B_te, Y_te, lam=1e-2):
    X1 = np.concatenate([B_tr, np.ones((len(B_tr), 1), dtype=np.float32)], axis=1)
    I = np.eye(X1.shape[1], dtype=np.float32); I[-1, -1] = 0.0
    W = np.linalg.solve(X1.T @ X1 + lam * I, X1.T @ Y_tr)
    pred = B_te @ W[:-1] + W[-1]
    ss_res = np.sum((Y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((Y_te - np.mean(Y_te, axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot)), W[:-1], W[-1]


def train_and_eval(name, data_tr, data_te, mu_oof, std_oof, alpha_dml, cfg, seed=0, steps=1400):
    torch.manual_seed(seed)
    np.random.seed(seed)
    DY, DM = 10, 20
    use_belief = cfg["belief"]
    M = cfg["M"]
    lag = cfg["lag"]
    use_dml = cfg["dml"]
    is_lewm = cfg.get("lewm", False)
    DB = (DY + DM) if use_belief else DY

    obs_enc = nn.Sequential(nn.Linear(OBS_DIM, 64), nn.SiLU(), nn.Linear(64, DY))
    belief_enc = ResidualBelief(DY, ACT_DIM, DM) if use_belief else None
    dyn_pred = DynPred(DB, ACT_DIM)
    readout = ParticleReadout(DB, DY, M=M)

    params = list(obs_enc.parameters()) + list(dyn_pred.parameters()) + list(readout.parameters())
    if belief_enc is not None:
        params += list(belief_enc.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-4)

    X_t = torch.tensor(data_tr["X"])
    A_t = torch.tensor(data_tr["A"])
    N = X_t.shape[0]
    t_anc = 12
    H = 4

    for _ in range(steps):
        idx = torch.randint(0, N, (128,))
        xb = X_t[idx, : t_anc + 1 + H]
        ab = A_t[idx, : t_anc + H]

        if is_lewm:
            y_all = obs_enc(xb.flatten(0, 1)).reshape(128, t_anc + 1 + H, DY)
            # Rollout belief for all steps
            B_bs, T_bs, _ = y_all.shape
            m = torch.zeros(B_bs, DM)
            bs = []
            for t in range(T_bs):
                ap = ab[:, t - 1] if t > 0 else torch.zeros(B_bs, ACT_DIM)
                m = belief_enc.gru(torch.cat([y_all[:, t], ap], -1), m)
                bs.append(torch.cat([y_all[:, t], m], -1))
            b_seq = torch.stack(bs, dim=1)
            b_hat = b_seq[:, t_anc]
            loss_pred = 0.0
            for k in range(H):
                b_hat = dyn_pred(b_hat, ab[:, t_anc + k])
                loss_pred = loss_pred + (b_hat - b_seq[:, t_anc + 1 + k]).pow(2).sum(-1).mean() / H
            bf = b_seq.reshape(-1, DB)
            bc = bf - bf.mean(0, keepdim=True)
            cov = (bc.T @ bc) / (bf.shape[0] - 1)
            loss = loss_pred + 0.5 * (bf.mean(0).pow(2).mean() + (cov - torch.eye(DB)).pow(2).mean())
        else:
            loss, _ = causal_jepa_loss(
                obs_enc,
                belief_enc,
                dyn_pred,
                readout,
                xb,
                ab,
                t_anchor=t_anc if use_belief else 0,
                n_neg=31,
                sigma_y=0.06,
                sigma_b=0.04,
                tau=0.15 if M > 1 else 0.25,
                lam_anc=0.05,
                beta_y=0.025 if M > 1 else 0.015,
                beta_b=0.005,
                lag=lag,
                mu_oof=mu_oof[idx] if use_dml else None,
                std_oof=std_oof[idx] if use_dml else None,
                alpha_dml=alpha_dml if use_dml else 0.0,
            ) if use_belief else causal_jepa_loss(
                obs_enc,
                None,
                dyn_pred,
                readout,
                xb[:, t_anc : t_anc + 1 + H],
                ab[:, t_anc : t_anc + H],
                t_anchor=0,
                n_neg=31,
                sigma_y=0.06,
                sigma_b=0.04,
                tau=0.15 if M > 1 else 0.25,
                lam_anc=0.05,
                beta_y=0.025 if M > 1 else 0.015,
                beta_b=0.005,
                lag=lag,
                mu_oof=mu_oof[idx] if use_dml else None,
                std_oof=std_oof[idx] if use_dml else None,
                alpha_dml=alpha_dml if use_dml else 0.0,
            )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        sched.step()

    # Evaluate ALL 5 Pillars on held-out test data!
    obs_enc.eval(); dyn_pred.eval(); readout.eval()
    if belief_enc is not None:
        belief_enc.eval()

    with torch.no_grad():
        def get_b_at_anc(d):
            xt = torch.tensor(d["X"][:, : t_anc + 1])
            at = torch.tensor(d["A"][:, :t_anc])
            y = obs_enc(xt.flatten(0, 1)).reshape(len(xt), t_anc + 1, DY)
            if use_belief:
                return belief_enc(y, at).numpy(), y[:, -1].numpy()
            return y[:, -1].numpy(), y[:, -1].numpy()

        B_tr, Y_tr = get_b_at_anc(data_tr)
        B_te, Y_te = get_b_at_anc(data_te)
        occ_te = data_te["OCC"][:, t_anc] > 0.5

        # Pillar 1: Controllable State + Occluded State + Hidden Wind u
        r2_pos_vis, W_pos, b_pos = ridge_r2(B_tr, data_tr["S_pos"][:, t_anc], B_te[~occ_te], data_te["S_pos"][~occ_te, t_anc])
        r2_pos_occ, _, _ = ridge_r2(B_tr, data_tr["S_pos"][:, t_anc], B_te[occ_te], data_te["S_pos"][occ_te, t_anc])
        r2_u, _, _ = ridge_r2(B_tr, data_tr["U_hid"][:, t_anc], B_te, data_te["U_hid"][:, t_anc])

        # Pillar 2: Policy-Confounded, Transient Action-Shake & Slow Distractors in obs_enc y_t!
        # (Probing y_t avoids trivially reading a_{t-1} out of the GRU input when da_t = 1.35 * a_{t-1})
        r2_dconf, _, _ = ridge_r2(Y_tr, data_tr["D_conf"][:, t_anc], Y_te, data_te["D_conf"][:, t_anc])
        r2_dact, _, _ = ridge_r2(Y_tr, data_tr["D_act"][:, t_anc], Y_te, data_te["D_act"][:, t_anc])
        r2_dslow, _, _ = ridge_r2(Y_tr, data_tr["D_slow"][:, t_anc], Y_te, data_te["D_slow"][:, t_anc])

        # Pillar 3: OOD Interventional do(a) 2-step Rollout MSE (unconfounded random do(a)!)
        _, W_y_pos, b_y_pos = ridge_r2(Y_tr, data_tr["S_pos"][:, t_anc], Y_te[~occ_te], data_te["S_pos"][~occ_te, t_anc])
        rng = np.random.RandomState(999)
        n_ood = 256
        a_do1 = torch.tensor(rng.uniform(-1.2, 1.2, size=(n_ood, 2)).astype(np.float32))
        a_do2 = torch.tensor(rng.uniform(-1.2, 1.2, size=(n_ood, 2)).astype(np.float32))
        b0 = torch.tensor(B_te[:n_ood])
        b1 = dyn_pred(b0, a_do1)
        b2 = dyn_pred(b1, a_do2)
        y2_particles = readout(b2).numpy()  # (n_ood, M, DY)
        pos2_pred = y2_particles.mean(axis=1) @ W_y_pos + b_y_pos
        # True 2-step do(a) pos
        p0 = data_te["S_pos"][:n_ood, t_anc]
        u0 = data_te["U_hid"][:n_ood, t_anc]
        p1_true = np.clip(0.86 * p0 + 0.32 * a_do1.numpy() + u0, -2.0, 2.0)
        p2_true = np.clip(0.86 * p1_true + 0.32 * a_do2.numpy() + u0, -2.0, 2.0)
        ood_do_mse = float(np.mean((pos2_pred - p2_true) ** 2))

        # Pillar 4: Stochastic Equal-Mean Bimodal Fork (Off-Manifold Rate when a_1 = +0.9!)
        _, W_y_fork, b_y_fork = ridge_r2(Y_tr, data_tr["S_fork"][:, t_anc], Y_te[~occ_te], data_te["S_fork"][~occ_te, t_anc])
        a_fork = torch.tensor(np.tile(np.array([0.0, 0.9], dtype=np.float32), (n_ood, 1)))
        y1_fork_p = readout(dyn_pred(b0, a_fork)).numpy()  # (n_ood, M, DY)
        fork_vals = (y1_fork_p @ W_y_fork + b_y_fork).squeeze(-1)  # (n_ood, M)
        # Valid modes are around -1.15 and +1.15; off-manifold = |fork_val| < 0.65!
        off_manifold = float(np.mean(np.abs(fork_vals) < 0.65))
        r2_fork, _, _ = ridge_r2(Y_tr, data_tr["S_fork"][:, t_anc], Y_te[~occ_te], data_te["S_fork"][~occ_te, t_anc])

    return {
        "r2_pos_vis": round(r2_pos_vis, 3),
        "r2_pos_occ": round(r2_pos_occ, 3),
        "r2_u": round(r2_u, 3),
        "r2_fork": round(r2_fork, 3),
        "r2_dconf": round(r2_dconf, 3),
        "r2_dact": round(r2_dact, 3),
        "r2_dslow": round(r2_dslow, 3),
        "ood_do_mse": round(ood_do_mse, 3),
        "off_manifold": round(off_manifold, 3),
    }


def main():
    t0 = time.time()
    configs = {
        "RNN-LeWM":              dict(belief=True,  M=1, lag=0, dml=False, lewm=True),
        "ACE-JEPA (Paper 1)":    dict(belief=False, M=1, lag=0, dml=False),
        "BACE-JEPA (Paper 2)":   dict(belief=True,  M=1, lag=0, dml=False),
        "Causal-JEPA (-Belief)": dict(belief=False, M=6, lag=1, dml=True),
        "Causal-JEPA (-DML/Lag)":dict(belief=True,  M=6, lag=0, dml=False),
        "Causal-JEPA (-DACE)":   dict(belief=True,  M=1, lag=1, dml=True),
        "Unified Causal-JEPA":   dict(belief=True,  M=6, lag=1, dml=True),
    }

    all_res = {k: [] for k in configs}
    for seed in range(3):
        d_tr = generate_gauntlet_data(n_ep=2000, T=22, seed=100 + seed)
        d_te = generate_gauntlet_data(n_ep=400, T=22, Q=d_tr["Q"], seed=200 + seed)
        mu_oof, std_oof, r2_oof, alpha = fit_crossfitted_propensity(torch.tensor(d_tr["X"]), torch.tensor(d_tr["A"]), t_anc=12)
        print(f"\n=== Seed {seed} | Cross-Fitted DML Propensity R^2_OOF = {r2_oof:.3f} (alpha = {alpha:.3f}) ===")
        for name, cfg in configs.items():
            m = train_and_eval(name, d_tr, d_te, mu_oof, std_oof, alpha, cfg, seed=seed)
            all_res[name].append(m)
            print(f"  {name:24s} | vis={m['r2_pos_vis']:.3f} occ={m['r2_pos_occ']:.3f} u={m['r2_u']:.3f} | "
                  f"dc={m['r2_dconf']:.3f} da={m['r2_dact']:.3f} ds={m['r2_dslow']:.3f} | "
                  f"doMSE={m['ood_do_mse']:.3f} | OffMan={m['off_manifold']:.3f}")

    summary = {}
    print("\n================ 3-SEED SUMMARY (5-DILEMMA GAUNTLET) ================")
    for name, rows in all_res.items():
        summary[name] = {k: [round(float(np.mean([r[k] for r in rows])), 3), round(float(np.std([r[k] for r in rows])), 3)] for k in rows[0]}
        s = summary[name]
        print(f"{name:24s} | occ={s['r2_pos_occ'][0]:.3f} u={s['r2_u'][0]:.3f} | "
              f"dc={s['r2_dconf'][0]:.3f} da={s['r2_dact'][0]:.3f} ds={s['r2_dslow'][0]:.3f} | "
              f"doMSE={s['ood_do_mse'][0]:.3f} | OffMan={s['off_manifold'][0]:.3f}")

    os.makedirs("/Users/michiel/Developer/play/jepa/causal-jepa/results", exist_ok=True)
    with open("/Users/michiel/Developer/play/jepa/causal-jepa/results/exp1_gauntlet_5dilemma.json", "w") as f:
        json.dump({"rows": all_res, "summary": summary, "elapsed_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"\nSaved results in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
