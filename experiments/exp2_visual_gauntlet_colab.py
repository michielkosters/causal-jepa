"""Colab GPU runner for Experiment 2 (32x32 RGB 4-Dilemma Visual Gauntlet) at 6,000 steps (3 seeds)."""
import os
import subprocess
import sys

if not os.path.exists("causal-jepa"):
    subprocess.run(["git", "clone", "-q", "https://github.com/michielkosters/causal-jepa.git"], check=True)

exp_path = os.path.abspath("causal-jepa/experiments/exp2_visual_gauntlet_32x32.py")
with open(exp_path, "r") as f:
    src = f.read()

# Patch hardcoded local path + enable CUDA
src = src.replace('sys.path.insert(0, "/Users/michiel/Developer/play/jepa/causal-jepa")',
                  f'sys.path.insert(0, {repr(os.path.abspath("causal-jepa"))})')
src = src.replace('DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")',
                  'DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")')
with open(exp_path, "w") as f:
    f.write(src)

out_json = "/content/exp2_visual_gauntlet_6000.json"
subprocess.run(
    [sys.executable, "-u", exp_path, "--steps", "6000", "--out", out_json],
    check=True,
)
with open(out_json, "r") as f:
    print("\n=== JSON_START ===", flush=True)
    print(f.read(), flush=True)
    print("=== JSON_END ===", flush=True)
