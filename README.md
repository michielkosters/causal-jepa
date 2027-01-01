# `Causal-JEPA`: Unified Decoder-Free Causal World Models in PyTorch

[![CI](https://github.com/michielkosters/causal-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/causal-jepa/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/michielkosters/causal-jepa/blob/main/notebooks/metaworld_colab_t4.ipynb)
[![Hub & Live 60-FPS Demos](https://img.shields.io/badge/🌐%20Live%20Demos-michielkosters.github.io%2Fjepa-00f5d4.svg)](https://michielkosters.github.io/jepa)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-1565C0.svg)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

**`Causal-JEPA`** unifies our two prior papers ([`ACE-JEPA`](https://github.com/michielkosters/ace-jepa) and [`BACE-JEPA`](https://github.com/michielkosters/bace-jepa)) with three new theoretical and algorithmic results into **one minimal, decoder-free, reward-free, EMA-free PyTorch package** (`causal_jepa/loss.py`) spanning **four strictly orthogonal axes**:

1. **Axis 1 — State & History (`BACE`):** Strictly memoryless, action-free observation targets $y_{t+k} = E_\theta(x_{t+k})$ + 1-line Residual Belief $b_t = [y_t, m_t]$ ($\partial y_{t+k}/\partial a_t \equiv 0$).
2. **Axis 2 — Offline Interventional Actions (`Lagged Backdoor DML`):** Out-of-fold cross-fitted propensity negatives $q_{\mathrm{OOF}}(a_0 \mid x_0)$ with Bernoulli shrinkage $\alpha = \mathrm{clip}(R^2_{\mathrm{OOF}}, 0, 1)$ + lagged contrast ($k \ge 1$) for transient camera-shake distractors.
3. **Axis 3 — Stochastic Risk (`Additive Coordinate-wise Smooth CRPS V-Statistic`):** $M$-particle predictor scored by the V-statistic coordinate-wise CRPS — strictly proper on deterministic empirical particle measures $\hat{Q}_M = \frac{1}{M}\sum_m \delta_{\hat{y}^{(m)}}$ for every marginal and additively separable for exact per-sample distractor cancellation (reduces to squared MSE at $M=1$).
4. **Axis 4 — Multi-Timescale Hierarchy (`H-ACE + 10-Line Non-Saturating Max-ReLU Quasimetric`):** Shared encoder $E_\theta$ across $\Delta=1$ and $\Delta=16$ macro-actions + non-saturating Max-ReLU Quasimetric head (MRN/IQE-inspired) for non-convex geodesic planning.

---

## Real-Rollout Visual Demos (Zero Faking, Pure Latent Planning)

### 1. 2-Wall `32×32` RGB S-Maze + Giant Slow & Fast Distractors (`0% → 100.0%` across 3 seeds)
![2-Wall S-Maze Geodesic Planning Demo](assets/smaze_geodesic_demo.gif)
*Live closed-loop latent planning rollouts (`experiments/make_smaze_geodesic_demo.py`): `Naive H-LeWM + MaxReLU-Q` collapses on the slow distractor orb (`0.575`), `Flat ACE-JEPA` gets trapped at Wall 1 (`1.509`), while **`Causal-JEPA (H-ACE + MaxReLU-Q)`** navigates around both walls to **`GOAL REACHED! (0.082)`**.*

### 2. Official Meta-World v3 (`window-open-v3`) — Fixed-Offline Shifted-Goal Visual CEM
![Meta-World v3 Visual CEM Demo](assets/metaworld_cem_demo.gif)
*Live closed-loop 3-step Visual CEM in pure latent space (`experiments/make_metaworld_cem_demo.py`, zero ground-truth state at test time) comparing `LeWM`, `A²-JEPA Offline (LeWM + 30·IDM)`, and `Causal-JEPA (DML Backdoor)`.*

### 3. Real-World `DROID` (`224×224` Franka Panda) — Visual Blackout Tracking
![Real-World DROID Blackout Tracking Demo](assets/droid_blackout_demo.gif)
*Tracking a real Franka Panda robot arm through mid-episode camera blackouts using `BACE` Residual Belief (`assets/droid_blackout_demo.mp4`).*

---

## Verified 3-Seed Results (All Backed by Raw JSONs in `results/`)

### 1. Individual Visual Pillar Benchmarks (`32×32` RGB CNNs, 3 Seeds)
![Visual Pillar Benchmarks](paper/fig1_pillars_breakthrough.png)

| Benchmark (`32×32` RGB, 3 Seeds) | Baselines | **`Causal-JEPA` Axis** | Margin |
| :--- | :--- | :--- | :---: |
| **Policy Confounding + Camera Shake** (`pillar_b_visual_confounding.json`) | `LeWM`: `0.004`; `IDM`: orb `0.857`, shake `0.957`; `ACE`: `0.312 / 0.923` | **`Lagged Backdoor`**: $R^2_s{=}$**`0.998`**, orb **`0.096`**, shake **`0.478`**, OOD **`0.009`** | **`8.9×↓` orb · `2.9×↓` OOD** |
| **Stochastic Pinball + 9× Orb** (`pillar_a_visual_stochastic.json`) | `ACE`: OffMan `0.968`, $H{=}4$ ED `0.817`; `WTA`: OffMan `0.165`, $H{=}4$ ED `0.909` | **`DACE` ($M{=}10$)**: $R^2{=}$**`0.930`**, OffMan **`0.186`**, $H{=}4$ ED **`0.298`** | **`5.2×↓` vs ACE · `2.7×↓` $H{=}4$** |
| **2-Wall S-Maze + Slow Distractors** (`pillar_d_visual_smaze_iqe.json`) | `H-LeWM+Q`: `1.7%`; `Flat ACE+Q`: `0.0%` | **`H-ACE+MaxReLU-Q`**: $R^2{=}$**`0.962`**, 48-Roll **`0.850`**, **Plan `100.0%` (60/60)** | **`0% → 100%`** |

### 2. Scaled NVIDIA L4 GPU & Robotics Benchmarks (`224×224` `DINOv2-Small` & `64×64` CNNs, 3 Seeds)
![Robotics Benchmarks](paper/fig2_robotics_benchmarks.png)

| GPU Benchmark (`224×224` `DINOv2-Small`, NVIDIA L4, 3 Seeds) | `LeWM (SIGReg)` | `A²-JEPA Offline` | `ACE-JEPA (Marg.)` | **`Causal-JEPA (DML)`** |
| :--- | :---: | :---: | :---: | :---: |
| **Meta-World `window-open-v3`** ($R^2_{\mathrm{OOF}}{=}0.673$) Pose $R^2$ ↑ / OOD / CEM ↓ | `0.081` / `0.0159` / `0.173` | `0.130` / `0.0159` / `0.210` | `0.133` / `0.0208` / **`0.101`** | **`0.177`** / `0.0230` / `0.108` |
| **Meta-World `drawer-open-v3`** ($R^2_{\mathrm{OOF}}{=}0.553$) Pose $R^2$ ↑ / OOD / CEM ↓ | `0.049` / `0.0061` / `0.093` | **`0.137`** / `0.0084` / **`0.061`** | `-0.049` / **`0.0038`** / `0.099` | `0.026` / `0.0049` / `0.092` |
| **Meta-World `push-v3`** ($R^2_{\mathrm{OOF}}{=}0.207$) Pose $R^2$ ↑ / OOD / CEM ↓ | `0.121` / `0.0043` / `0.062` | **`0.240`** / **`0.0026`** / **`0.028`** | `0.154` / `0.0033` / `0.039` | `0.187` / `0.0034` / `0.045` |
| **Meta-World `224²` 3-Task Mean Visual CEM ↓** | `0.109` | `0.100` | **`0.080`** | **`0.082`** |
| **Real-World `DROID-100`** (98 labs) Clean 7-DoF $R^2$ ↑ | `-0.080 ± 0.024` | `-0.059 ± 0.021` | **`+0.209 ± 0.031`** | **`+0.140 ± 0.030`** |
| **Real-World `DROID-100`** 3-Step Open-Loop Rollout MSE ↓ | `96.01` | `776.59` | **`1.17`** | **`1.81`** |

- **Official Meta-World v3 (`64×64` CNNs from scratch, 4 tasks including `push-v3 + DAVIS-2017`, `results/exp4_metaworld_offline.json`):** 4-task mean Shifted-Goal Visual CEM distance: **`ACE-JEPA` (`0.161`) & `Causal-JEPA` (`0.166`)** beat `A²-JEPA Offline` (`0.204`, +23% worse) and `LeWM` (`0.220`, +33% worse) on **all 4 tasks**; `4.0×` higher Action-Effect Direction Cosine on `window-open-v3` (`0.294` vs `0.073`).
- **MuJoCo `Reacher-v5` + 1,380 real `DAVIS-2017` frames (`results/exp3_mujoco_reacher_davis_offline.json`):** **`ACE-JEPA`** beats `A²-JEPA Offline` **`2.25×`** on Pose $R^2$ (`0.662` vs `0.294`) and **`2.7×`** on Shifted-Goal CEM (`0.035` vs `0.097`); note that `Causal-JEPA` with aggressive ramped $\alpha = R^2_{\mathrm{OOF}}/0.15 = 0.81$ scored `0.306 ± 0.36` / `0.063`, motivating unamplified $\alpha = \mathrm{clip}(R^2_{\mathrm{OOF}}, 0, 1)$.
- **Honest nuance on clean frozen DINOv2 & CLS-token DROID:** On clean, distractor-free `drawer-open-v3` and `push-v3` with frozen `DINOv2-Small`, `A²-JEPA Offline` achieves higher single-task Pose $R^2$ and lower CEM, whereas `Causal-JEPA` / `ACE-JEPA` win `window-open-v3` (highest confounding, `2×` better CEM), the 3-task mean CEM, all 4 from-scratch CNN Meta-World tasks, MuJoCo + DAVIS clutter, and cut real-world `DROID-100` 3-step rollout MSE by **`53–665×`**. Note that on `exp5` (single-vector CLS tokens), all 4 models score near-zero on 3-frame blackouts (`-0.009`/`-0.025` vs `-0.067`/`-0.089`), whereas 256-patch spatial-attention `BACE` retains `+0.415` (`bace-jepa`).

### 3. All-in-One Multi-Dilemma Gauntlets (3 Seeds)
- **5-Dilemma Vector Gauntlet + Leave-One-Out Ablation (`results/exp1_gauntlet_5dilemma.json`):** Removing *any* single axis collapses its pillar (`-Belief`: `occ=-0.098`; `-DML/Lag`: `doMSE=3.137`; `-DACE`: `OffMan=1.000`), while **`Unified Causal-JEPA` (Additive CRPS)** avoids catastrophic failure on all pillars (`OffMan=0.202`, `doMSE=1.174`, `u=0.532`; honest trade-off: adding `lag=1` + $M=6$ trades off occluded $R^2$ `0.151` vs `BACE 0.593` and slow-distractor probe `0.440` vs `BACE 0.067`).
- **All-in-One `32×32` RGB Visual Multi-Dilemma Gauntlet (`results/exp2_visual_gauntlet.json` @ 1,800 MPS steps & `exp2_visual_gauntlet_6000_colab.json` @ 6,000 NVIDIA L4 steps):** Even at **6,000 steps on NVIDIA L4 GPU**, all three baselines (`Naive H-LeWM`, `ACE-JEPA`, `BACE-JEPA`) **still collapse (`Vis R² ≤ -0.010`)**. **`Unified Causal-JEPA`** is the only non-collapsed model — reaching **`Vis R² = 0.901` & `OccLoc R² = +0.453`** on Seed 0 (`0.786 / +0.148` on Seed 2; 3-seed mean `OccLoc R²` flips from `-0.602 → +0.171`) while zeroing all three distractors (`Orb=-0.007, Shake=0.039, Slow=0.002`). *(Honest finding: at 6,000 steps Seed 1 did not converge [`0.007`], yielding 3-seed mean `Vis R² = 0.565` vs `0.594` at 1,800 steps, and off-manifold error regressed [`0.121 → 0.546` at 1-step, `0.146 → 0.462` at $H=4$]; stable 4-dilemma joint optimization and 2-wall planning remain open work.)*

---

## Install, Usage & Tests

```bash
pip install git+https://github.com/michielkosters/causal-jepa.git
pytest -v  # 9/9 mathematical property & unit tests pass in <1s
```

```python
from causal_jepa import causal_jepa_loss, macro_causal_jepa_loss, MaxReLUQuasimetricHead

# Drop-in unified Causal-JEPA training step (MDP or POMDP, deterministic or M-particle CRPS, marginal or DML)
loss, metrics = causal_jepa_loss(
    obs_enc, belief_enc, dyn_pred, readout, x_seq, a_seq,
    t_anchor=t_anc, n_neg=31, lag=1,
    mu_oof=mu_oof, std_oof=std_oof, alpha_dml=alpha,  # alpha = clip(R^2_OOF, 0, 1)
)
```

---

## Honest Limitations & Identifiability Boundaries
1. **Rigidly-coupled persistent action effects** (e.g., a robot arm's own shadow moving deterministically with the arm) are causally isomorphic to $s_t$ under $\mathrm{do}(a_t)$ and cannot be separated without task supervision.
2. **Offline policy overlap ($\mathrm{Var}(a_t \mid x_t) > 0$)** is required for interventional identification; zero-noise deterministic behavior policies remain fundamentally non-identifiable offline.
3. **Compute scale:** While Suite 2 scales to `224×224` `DINOv2-Small` on NVIDIA L4 GPUs (150 eps/task Meta-World v3 and 98-lab `DROID-100`), scaling to 10,000+ real-robot episodes and end-to-end unfrozen ViT backbones remains open work.

## Citation
```bibtex
@article{kosters2026causaljepa,
  title={Causal-JEPA: Unifying State, History, Interventional Action, Stochastic Risk, and Hierarchical Planning in Decoder-Free World Models},
  author={Kosters, Michiel},
  year={2026},
  note={Code and raw results: https://github.com/michielkosters/causal-jepa}
}
```

## AI Assistance Disclosure
This repository, paper, theoretical analysis, and experimental suite were developed with the assistance of **Gemini Neon**, with all empirical runs executed and verified on local Apple Silicon (MPS) and Google Colab NVIDIA L4 GPU hardware.
