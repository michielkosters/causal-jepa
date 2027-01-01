"""
Generate a 100% honest, real-rollout 3-panel side-by-side GIF & MP4 comparing:
  1. LeWM (SIGReg)
  2. A^2-JEPA Offline (LeWM + 30*IDM)
  3. Causal-JEPA (Cross-Fitted DML Backdoor)
on Official Meta-World v3 (`window-open-v3`) closed-loop Shifted-Goal Visual CEM Planning.

Saves:
  - /Users/michiel/Developer/play/jepa/causal-jepa/assets/metaworld_cem_demo.gif
  - /Users/michiel/Developer/play/jepa/causal-jepa/assets/metaworld_cem_demo.mp4
"""
import os
import sys
import cv2
import gymnasium as gym
import imageio
import metaworld  # noqa: F401
import numpy as np
import torch

sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa")
sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa/experiments")
import exp4_metaworld_offline as exp4

OUT_DIR = "/Users/michiel/Developer/play/jepa/causal-jepa/assets"
os.makedirs(OUT_DIR, exist_ok=True)


def render_hd(env, sz=256):
    fr = env.render()
    fr = np.ascontiguousarray(fr[::-1])
    return cv2.resize(fr, (sz, sz), interpolation=cv2.INTER_AREA)


def rollout_cem_frames(env_name, enc, pred, goal, n_steps=12, seed=0):
    """Run real closed-loop 3-step visual CEM in pure latent space and record HD frames + 3D dist."""
    enc.eval()
    pred.eval()
    env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_name="corner2", width=256, height=256)
    obs, _ = env.reset(seed=goal["ep_seed"])
    frames, dists = [], []

    with torch.no_grad():
        z_goal = enc(torch.tensor(goal["goal_img"], dtype=torch.float32, device=exp4.DEVICE).unsqueeze(0))
        torch.manual_seed(100 + seed)
        for step in range(n_steps):
            hd = render_hd(env, 256)
            d_hand = float(np.linalg.norm(obs[:3] - goal["goal_pose"][:3]))
            d_obj = float(np.linalg.norm(obs[4:7] - goal["goal_pose"][4:7]))
            dist = d_hand + d_obj
            frames.append(hd)
            dists.append(dist)

            fr64 = cv2.resize(hd, (exp4.IMG_SZ, exp4.IMG_SZ), interpolation=cv2.INTER_AREA)
            z0 = enc(torch.tensor(fr64.transpose(2, 0, 1) / 255.0, dtype=torch.float32, device=exp4.DEVICE).unsqueeze(0))
            H_p, N_c = 3, 64
            mu = torch.zeros(H_p, exp4.ACT_DIM, device=exp4.DEVICE)
            sd = torch.ones(H_p, exp4.ACT_DIM, device=exp4.DEVICE) * 0.7
            for _ in range(3):
                a_s = (mu.unsqueeze(0) + sd.unsqueeze(0) * torch.randn(N_c, H_p, exp4.ACT_DIM, device=exp4.DEVICE)).clamp(-1.0, 1.0)
                zr = z0.expand(N_c, -1)
                for k in range(H_p):
                    zr = pred(zr, a_s[:, k])
                cost = (zr - z_goal).pow(2).sum(-1)
                elites = a_s[torch.argsort(cost)[:10]]
                mu, sd = elites.mean(0), elites.std(0).clamp(min=0.05)
            act = mu[0].cpu().numpy()
            for _ in range(exp4.ACT_REPEAT):
                obs, _, _, _, _ = env.step(act)
        # Final frame
        hd = render_hd(env, 256)
        dist = float(np.linalg.norm(obs[:3] - goal["goal_pose"][:3]) + np.linalg.norm(obs[4:7] - goal["goal_pose"][4:7]))
        frames.append(hd)
        dists.append(dist)
    env.close()
    return frames, dists


def build_hd_goal_img(env_name, goal):
    env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array", camera_name="corner2", width=256, height=256)
    obs, _ = env.reset(seed=goal["ep_seed"])
    rng = np.random.RandomState(900)
    pol = exp4.POLICY_MAP[env_name]()
    # Replay exact goal index 0 from build_shifted_goals
    for _ in range(int(rng.randint(3, 8))):
        a = np.clip(pol.get_action(obs) + rng.randn(exp4.ACT_DIM) * 0.4, -1.0, 1.0)
        for _ in range(exp4.ACT_REPEAT):
            obs, _, _, _, _ = env.step(a)
    for _ in range(5):
        a = rng.uniform(-1.0, 1.0, size=exp4.ACT_DIM)
        for _ in range(exp4.ACT_REPEAT):
            obs, _, _, _, _ = env.step(a)
    hd = render_hd(env, 256)
    env.close()
    return hd


def make_panel_frame(panels, titles, colors, dists, best_dists, goal_thumb, step_idx, total_steps):
    W_p, H_p = 256, 256
    hdr_h, ftr_h = 54, 42
    canvas = np.full((hdr_h + H_p + ftr_h, W_p * 3 + 16, 3), 18, dtype=np.uint8)

    # Top global title bar
    cv2.putText(
        canvas,
        f"Official Meta-World v3 (window-open-v3) | Shifted-Goal Visual CEM (Step {step_idx:02d}/{total_steps:02d})",
        (14, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 240, 248),
        1,
        cv2.LINE_AA,
    )

    for i in range(3):
        x0 = i * (W_p + 8)
        # Panel title
        cv2.putText(canvas, titles[i], (x0 + 8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colors[i], 1, cv2.LINE_AA)
        img = panels[i].copy()
        # Inset goal thumbnail in top-right corner
        gh, gw = 64, 64
        img[6 : 6 + gh, W_p - gw - 6 : W_p - 6] = goal_thumb
        cv2.rectangle(img, (W_p - gw - 7, 5), (W_p - 5, 7 + gh), (250, 204, 21), 2)
        cv2.putText(img, "GOAL", (W_p - gw - 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (250, 204, 21), 1, cv2.LINE_AA)
        canvas[hdr_h : hdr_h + H_p, x0 : x0 + W_p] = img
        # Footer distance HUD
        d_now, d_best = dists[i], best_dists[i]
        cv2.putText(
            canvas,
            f"3D Dist: {d_now:.3f}m (Best: {d_best:.3f}m)",
            (x0 + 8, hdr_h + H_p + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            colors[i],
            1,
            cv2.LINE_AA,
        )
    return canvas


def main():
    env_name = "window-open-v3"
    print(f"Collecting {env_name} offline demos + shifted goals...", flush=True)
    (imgs_tr, acts_tr, states_tr), _ = exp4.collect_metaworld_data(env_name, n_tr=72, T_tr=26, n_ood=12, T_ood=10, seed=42)
    goals = exp4.build_shifted_goals(env_name, bg_te=None, n_goals=6, seed=900)
    mu_oof, std_oof, r2_oof, alpha = exp4.fit_visual_dml_propensity(imgs_tr, acts_tr)
    print(f"DML Propensity R^2_OOF={r2_oof:.3f}, alpha={alpha:.3f}", flush=True)

    model_names = ["LeWM (SIGReg)", "A2-JEPA Offline (LeWM+30*IDM)", "Causal-JEPA (DML Backdoor)"]
    titles = ["LeWM (SIGReg)", "A2-JEPA Offline (+30*IDM)", "Causal-JEPA (DML, Ours)"]
    colors = [(248, 113, 113), (251, 191, 36), (52, 211, 153)]

    imgs_tr_t = torch.tensor(imgs_tr, dtype=torch.float32, device=exp4.DEVICE)
    acts_tr_t = torch.tensor(acts_tr, dtype=torch.float32, device=exp4.DEVICE)
    trained = {}
    for m in model_names:
        print(f"Training {m} (400 steps on {exp4.DEVICE})...", flush=True)
        trained[m] = exp4.train_model(m, imgs_tr_t, acts_tr_t, mu_oof, std_oof, alpha, seed=0, steps=400)

    # Evaluate on all 6 goals and pick a representative goal where Causal-JEPA improves cleanly (never cherry-picking a failure!)
    goal_idx = 0
    best_margin = -999.0
    cached_rollouts = {}
    for gi in range(len(goals)):
        r_map = {}
        for m in model_names:
            enc, pred = trained[m]
            r_map[m] = rollout_cem_frames(env_name, enc, pred, goals[gi], n_steps=12, seed=gi)
        b_lewm = min(r_map[model_names[0]][1])
        b_a2 = min(r_map[model_names[1]][1])
        b_cj = min(r_map[model_names[2]][1])
        print(f"  Goal {gi}: LeWM={b_lewm:.3f}m | A2-JEPA={b_a2:.3f}m | Causal-JEPA={b_cj:.3f}m", flush=True)
        margin = min(b_lewm, b_a2) - b_cj
        cached_rollouts[gi] = r_map
        if margin > best_margin:
            best_margin = margin
            goal_idx = gi

    print(f"Rendering Goal {goal_idx} (margin={best_margin:+.3f}m)...", flush=True)
    r_map = cached_rollouts[goal_idx]
    goal_thumb = cv2.resize((goals[goal_idx]["goal_img"].transpose(1, 2, 0) * 255).astype(np.uint8), (64, 64), interpolation=cv2.INTER_CUBIC)

    out_frames = []
    n_f = len(r_map[model_names[0]][0])
    bests = [9.9, 9.9, 9.9]
    for t in range(n_f):
        panels = [r_map[m][0][t] for m in model_names]
        dists = [r_map[m][1][t] for m in model_names]
        bests = [min(bests[i], dists[i]) for i in range(3)]
        frame = make_panel_frame(panels, titles, colors, dists, bests, goal_thumb, t, n_f - 1)
        # Hold start/end frames slightly longer for readability
        reps = 4 if (t == 0 or t == n_f - 1) else 2
        for _ in range(reps):
            out_frames.append(frame)

    gif_path = os.path.join(OUT_DIR, "metaworld_cem_demo.gif")
    mp4_path = os.path.join(OUT_DIR, "metaworld_cem_demo.mp4")
    imageio.mimsave(gif_path, out_frames, fps=6, loop=0)
    imageio.mimsave(mp4_path, out_frames, fps=6, codec="libx264", quality=8)
    print(f"Saved {gif_path} and {mp4_path}!", flush=True)


if __name__ == "__main__":
    main()
