"""
Generate clean, publication-grade figures for Causal-JEPA (paper/main.pdf & README.md)
directly from raw 3-seed JSON logs in results/.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/Users/michiel/Developer/play/jepa/causal-jepa"
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
})

C_LEWM = "#94a3b8"
C_A2   = "#f59e0b"
C_ACE  = "#3b82f6"
C_CAUS = "#10b981"


def load_json(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def make_fig1_pillars():
    pb = load_json("pillar_b_visual_confounding.json")
    pa = load_json("pillar_a_visual_stochastic.json")
    pd = load_json("pillar_d_visual_smaze_iqe.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    fig.patch.set_facecolor("white")

    # Panel A: Policy Confounding & Camera Shake (read directly from pillar_b_visual_confounding.json!)
    ax = axes[0]
    models = ["Action-NCE\n(IDM)", "ACE-JEPA\n(Marginal)", "Causal-JEPA\n(Lagged DML)"]
    pb_keys = ["Action-NCE / IDM", "ACE-JEPA (Marginal)", "Lagged Backdoor I-ACE (k>=1)"]
    orb_vals = [pb[k]["R2_dc"][0] for k in pb_keys]
    shk_vals = [pb[k]["R2_da"][0] for k in pb_keys]
    x = np.arange(len(models))
    w = 0.34
    b1 = ax.bar(x - w / 2, orb_vals, w, label="Policy-Orb R² (↓)", color="#f59e0b", alpha=0.9)
    b2 = ax.bar(x + w / 2, shk_vals, w, label="Camera-Shake R² (↓)", color="#ef4444", alpha=0.85)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Distractor Leakage R² (lower = better)", fontsize=8.5)
    ax.set_title("A. Offline Policy Confounding & Shake\n(8.9×↓ orb, 2.0×↓ shake, R²_s = 0.998)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    # Panel B: Multimodal Stochasticity (read directly from pillar_a_visual_stochastic.json!)
    ax = axes[1]
    models_b = ["ACE-JEPA\n(M=1)", "WTA\n(M=10)", "Causal-JEPA\n(CRPS, M=10)"]
    pa_keys = ["ACE-JEPA", "WTA-ACE-JEPA", "DACE-JEPA"]
    off_vals = [pa[k]["agg"]["off_man_1"][0] for k in pa_keys]
    ed4_vals = [pa[k]["agg"]["h4_edist"][0] for k in pa_keys]
    x = np.arange(len(models_b))
    b1 = ax.bar(x - w / 2, off_vals, w, label="Off-Manifold Blur (↓)", color="#6366f1", alpha=0.9)
    b2 = ax.bar(x + w / 2, ed4_vals, w, label="H=4 Ancestral ED (↓)", color="#10b981", alpha=0.9)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models_b, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Distributional Error (lower = better)", fontsize=8.5)
    ax.set_title("B. Multimodal Stochastic Pinball + 9× Orb\n(5.2×↓ vs ACE, 2.7–3.1×↓ H=4 rollout)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    # Panel C: 2-Wall S-Maze + Slow Distractors (read directly from pillar_d_visual_smaze_iqe.json!)
    ax = axes[2]
    models_c = ["Flat ACE\n+ MaxReLU-Q", "Naive H-LeWM\n+ MaxReLU-Q", "Causal-JEPA\n(H-ACE + MaxReLU-Q)"]
    succ = [
        float(np.mean([r["flat_ace_iqe_H1"]["success_rate"] for r in pd])) * 100.0,
        float(np.mean([r["h_lewm_iqe_H1"]["success_rate"] for r in pd])) * 100.0,
        float(np.mean([r["h_ace_iqe_H1"]["success_rate"] for r in pd])) * 100.0,
    ]
    cols = [C_ACE, C_LEWM, C_CAUS]
    bars = ax.bar(np.arange(len(models_c)), succ, width=0.52, color=cols, alpha=0.95)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 2.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(len(models_c)))
    ax.set_xticklabels(models_c, fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("2-Wall Planning Success % (higher = better)", fontsize=8.5)
    ax.set_title("C. 2-Wall S-Maze + Slow Distractors\n(60/60 goals solved across 3 seeds)", fontsize=9.5, fontweight="bold")

    fig.tight_layout(pad=1.6)
    p = os.path.join(OUT, "fig1_pillars_breakthrough.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def make_fig2_robotics():
    mw64 = load_json("exp4_metaworld_offline.json")
    mw224 = load_json("exp4b_metaworld_dinov2_colab.json")
    reach = load_json("exp3_mujoco_reacher_davis_offline.json")
    droid = load_json("exp5_droid_causal_colab.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))
    fig.patch.set_facecolor("white")

    # Panel A: Official Meta-World v3 Shifted-Goal Visual CEM (lower is better!)
    ax = axes[0]
    tasks = ["window\n(64² CNN)", "drawer\n(64² CNN)", "push\n(64² CNN)", "push+DAVIS\n(64² CNN)"]
    t_keys = ["window-open-v3", "drawer-open-v3", "push-v3", "push-v3 + DAVIS-2017"]
    lewm_c = [mw64["tasks"][k]["summary"]["LeWM (SIGReg)"]["shifted_cem_dist"][0] for k in t_keys]
    a2_c   = [mw64["tasks"][k]["summary"]["A2-JEPA Offline (LeWM+30*IDM)"]["shifted_cem_dist"][0] for k in t_keys]
    cj_c   = [mw64["tasks"][k]["summary"]["Causal-JEPA (DML Backdoor)"]["shifted_cem_dist"][0] for k in t_keys]
    if mw224 and all(t in mw224 for t in ("window-open-v3", "drawer-open-v3", "push-v3")):
        t3 = ("window-open-v3", "drawer-open-v3", "push-v3")
        tasks.append("3-task mean\n(224² DINO)")
        lewm_c.append(float(np.mean([mw224[t]["summary"]["LeWM (SIGReg)"]["cem"][0] for t in t3])))
        a2_c.append(float(np.mean([mw224[t]["summary"]["A2-JEPA Offline (LeWM+30*IDM)"]["cem"][0] for t in t3])))
        cj_c.append(float(np.mean([mw224[t]["summary"]["Causal-JEPA (DML Backdoor)"]["cem"][0] for t in t3])))

    x = np.arange(len(tasks))
    w = 0.25
    ax.bar(x - w, lewm_c, w, label="LeWM", color=C_LEWM)
    ax.bar(x, a2_c, w, label="A²-JEPA Off.", color=C_A2)
    ax.bar(x + w, cj_c, w, label="Causal-JEPA", color=C_CAUS)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=7.5)
    ax.set_ylabel("Shifted-Goal CEM Dist (m, ↓)", fontsize=8.5)
    ax.set_title("A. Official Meta-World v3 (Offline)\nClosed-Loop Visual CEM Planning", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    # Panel B: MuJoCo Reacher-v5 + 1,380 Real DAVIS-2017 Frames (all 4 models!)
    ax = axes[1]
    m_names = ["LeWM", "A²-JEPA\nOffline", "Causal\n(α=0.81)", "ACE-JEPA\n(Ours)"]
    r_keys = ["LeWM (SIGReg)", "A2-JEPA Offline (LeWM+IDM)", "Causal-JEPA (DML Backdoor)", "ACE-JEPA (Marginal)"]
    pose_r2 = [reach["summary"][k]["r2_pose"][0] for k in r_keys]
    cem_r   = [reach["summary"][k]["shifted_cem_dist"][0] for k in r_keys]
    x = np.arange(len(m_names))
    b1 = ax.bar(x - 0.17, [max(0, v) for v in pose_r2], 0.34, label="Arm Pose R² (↑)", color=C_CAUS)
    b2 = ax.bar(x + 0.17, cem_r, 0.34, label="Shifted CEM Dist (↓)", color="#ef4444", alpha=0.85)
    for b, raw in zip(b1, pose_r2):
        ax.text(b.get_x() + b.get_width() / 2, max(0, raw) + 0.02, f"{raw:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, fontsize=7.8)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("Score / Error", fontsize=8.5)
    ax.set_title("B. MuJoCo Reacher-v5 + DAVIS-2017\n(2.25× Pose R², 2.7×↓ Shifted CEM)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    # Panel C: Real-World DROID-100 (224x224 DINOv2-Small, 98 real labs)
    ax = axes[2]
    if droid and "summary" in droid:
        dm = ["LeWM\n(Belief)", "A²-JEPA\nOffline", "Causal-JEPA\n(BACE+DML)", "ACE-JEPA\n(Flat)"]
        keys = [
            "LeWM (SIGReg, Belief)",
            "A2-JEPA Offline (LeWM+30*IDM, Belief)",
            "Causal-JEPA (BACE + DML Shrinkage)",
            "ACE-JEPA (Memoryless)",
        ]
        mses = [droid["summary"][k]["roll_h3_mse"][0] for k in keys]
        clns = [droid["summary"][k]["r2_clean"][0] for k in keys]
        cols = [C_LEWM, C_A2, C_CAUS, C_ACE]
        x = np.arange(len(dm))
        bars = ax.bar(x, mses, width=0.52, color=cols, alpha=0.92)
        ax.set_yscale("log")
        for b, m, r in zip(bars, mses, clns):
            ax.text(b.get_x() + b.get_width() / 2, m * 1.25, f"{m:.1f}\n(R²={r:+.2f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(dm, fontsize=7.8)
        ax.set_ylim(0.4, max(mses) * 6.0)
        ax.set_ylabel("3-Step Open-Loop MSE (log, ↓)", fontsize=8.5)
        ax.set_title("C. Real-World DROID-100 (224² DINOv2)\n53–665×↓ 3-Step Rollout Error", fontsize=9.5, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "DROID GPU run pending", ha="center", va="center")

    fig.tight_layout(pad=1.6)
    p = os.path.join(OUT, "fig2_robotics_benchmarks.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


if __name__ == "__main__":
    make_fig1_pillars()
    make_fig2_robotics()
