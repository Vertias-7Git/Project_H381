"""Check that DDIM-from-noise actually depends on the conditioning.

Before the fix in ``diffusion2d.ddim`` the time schedule collapsed to
``np.linspace(0, 0, steps)`` whenever ``start_frac == 0``, so "sampling from
noise" never started from x_T and the output was almost independent of the
observation channel (see the identical ``diff_f1`` values in
results/maps_eval_sdestudy.json).  This script prints the per-rate check.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

# slim 版：把上一级 multicity/ 加入 sys.path，从而可以直接 `python tools/t_sampler.py`
# 运行（原脚本依赖调用方已设置好 PYTHONPATH）。
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.chdir(HERE)          # 下面用的 data/ 与 models/ 都是相对 multicity/ 的路径

import map_pipeline as mp                      # noqa: E402
from diffusion2d import CondDiffusion          # noqa: E402
from eval_maps import build, VARIANTS          # noqa: E402

torch.set_num_threads(4)
CHANNELS = VARIANTS["full"]

maps = mp.load_all("data/multicity_maps.npz")
model = CondDiffusion.load("models/diff_full.pt", base=16, depth=2)
print("T =", model.T, "n_cond =", model.n_cond)

outs = {}
for city in ("city_18_denver_3p5", "city_5_philadelphia_3p5"):
    sc = maps[city]
    for rate in (0.01, 0.05):
        cond, obs, exc, mask = build(sc, rate, 0, 4242, "uniform", CHANNELS)
        p = model.ddim(cond, steps=30, seed=0)[0]
        s = mp.binary_scores(p > 0.5, sc.obstructed, sc.valid)
        outs[(city, rate)] = p
        print(f"{city:26s} rate={rate:<5} n_obs={len(obs['idx']):5d} "
              f"mean={p.mean():.4f} f1={s['f1']:.4f} bal={s['balanced_acc']:.4f}")

d = np.abs(outs[("city_18_denver_3p5", 0.01)] - outs[("city_18_denver_3p5", 0.05)]).mean()
print(f"\nmean |p(rate=0.01) - p(rate=0.05)| = {d:.6f}  (0 => conditioning ignored)")
