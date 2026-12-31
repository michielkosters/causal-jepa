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

## Verified 3-Seed Results (All Backed by Raw JSONs in `results/`)

### 1. Individual Visual Pillar Benchmarks (`32×32` RGB CNNs, 3 Seeds, MPS)
| Benchmark (`32×32` RGB, 3 Seeds) | Baselines | **`Causal-JEPA` Axis** | Margin |
| :--- | :--- | :--- | :---: |
| **Policy Confounding + Camera Shake** | `LeWM`: `0.004`; `IDM`: orb `0.857`, shake `0.957`; `ACE`: `0.312 / 0.923` | **`Lagged Backdoor`**: $R^2_s{=}$**`0.998`**, orb **`0.096`**, shake **`0.478`**, OOD **`0.009`** | **`8.9×↓` orb · `2.8×↓` OOD** |
| **Stochastic Pinball + 9× Orb** | `ACE`: OffMan `0.968`, $H{=}4$ ED `0.817`; `WTA`: $H{=}4$ ED `0.909` | **`DACE` ($M{=}10$)**: $R^2{=}$**`0.930`**, OffMan **`0.186`**, $H{=}4$ ED **`0.298`** | **`5.2×↓` blur · `2.7×↓` $H{=}4$** |
| **2-Wall S-Maze + Slow Distractors** | `H-LeWM+IQE`: `1.7%`; `Flat ACE+IQE`: `0.0%` | **`H-ACE+IQE`**: $R^2{=}$**`0.962`**, 48-Roll **`0.850`**, **Plan `100.0%` (60/60)** | **`0% → 100%`** |

### 2. Official Meta-World v3 (`64×64` RGB, 3 Seeds, Fixed-Offline Expert Demos) & MuJoCo `Reacher-v5 + DAVIS-2017`
- **Official Meta-World v3 (4 tasks: `window-open-v3`, `drawer-open-v3`, `push-v3`, `push-v3 + DAVIS`):**
  - 4-task mean Shifted-Goal Visual CEM distance: **`ACE-JEPA` (`0.161`) & `Causal-JEPA` (`0.166`)** vs `A²-JEPA Offline (LeWM+30·IDM)` (`0.204`, +23% worse) and `LeWM` (`0.220`, +33% worse).
  - On strongly confounded `window-open-v3` ($R^2_{\mathrm{OOF}}=0.598$): **`Causal-JEPA`** gets **`4.0×` higher Action-Effect Direction Cosine** (`0.294` vs `0.073` `A²-JEPA Offline`) and lowest OOD `do(a)` MSE (`0.01001`).
- **MuJoCo `Reacher-v5` + 1,380 real `DAVIS-2017` frames:** **`ACE-JEPA`** beats `A²-JEPA Offline` **`2.25×`** on Pose $R^2$ (`0.662` vs `0.294`) and **`2.8×`** on Shifted-Goal CEM (`0.035` vs `0.097`).
- **Real-World `DROID` `224×224` (`lerobot/droid_100`):** Held-out $R^2_{\mathrm{OOF}} = -0.163$ (unobserved human goals); Cross-Fitted DML Shrinkage sets $\alpha = 0$, preserving marginal `ACE-JEPA` (`0.431` arm $R^2$) with zero propensity overfitting.

### 3. All-in-One Multi-Dilemma Gauntlets (3 Seeds)
- **5-Dilemma Vector Gauntlet + Leave-One-Out Ablation (`results/exp1_gauntlet_5dilemma.json`):** Removing *any* single axis collapses its pillar (`-Belief`: `occ=-0.098`; `-DML/Lag`: `doMSE=3.137`; `-DACE`: `OffMan=1.000`), while **`Unified Causal-JEPA` (Additive CRPS)** avoids catastrophic failure on all pillars (`OffMan=0.202`, `doMSE=1.174`, `u=0.532`).
- **All-in-One `32×32` RGB Visual Multi-Dilemma Gauntlet (`results/exp2_visual_gauntlet.json`):** `Naive H-LeWM` (`-0.057`), `ACE-JEPA` (`-0.008`, `da=0.950`), and `BACE-JEPA` (`0.012`, `da=0.858`) all collapse; **`Unified Causal-JEPA`** is the only model recovering the visual agent (**`0.594 ± 0.071`**) and wind (**`0.211`**) while zeroing all three distractors (**`dc=0.033, da=0.045, ds=0.047`**) and cutting off-manifold collapse **`4.2×`** (`0.121 / 0.146`). *(Honest finding: single-step `lag=1` perturbation creates a from-scratch CNN SNR bottleneck limiting 25-step 2-wall planning to `0.8%` vs `100.0%` without camera-shake lag.)*

---

## Install & Test

```bash
pip install git+https://github.com/michielkosters/causal-jepa.git
pytest -v  # 6/6 mathematical property & unit tests pass in <1s
```

## AI Assistance Disclosure
This repository, paper, theoretical analysis, and experimental suite were developed with the assistance of **Gemini Neon**, with all empirical runs executed and verified on local Apple Silicon (MPS) hardware.
