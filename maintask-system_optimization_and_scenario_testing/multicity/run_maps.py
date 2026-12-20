"""Task 3 driver — reconstruction of the occlusion map on the 21 real cities."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_pipeline import (SHADOW_SIGMA_DB, binary_scores, k2_eff_mask,   # noqa: E402
                          load_all, observe, otsu_threshold, physics_score,
                          reconstruct_idw, sample_cells, select_threshold)

DATA = os.path.join(HERE, "data", "multicity_maps.npz")
RESULTS = os.path.join(HERE, "results")


def run(args):
    scenes = load_all(args.data)
    names = sorted(scenes)
    if args.cities:
        keep = set(args.cities.split(","))
        names = [n for n in names if n in keep]
    rates = [float(r) for r in args.rates.split(",")]
    out = {r: {} for r in rates}
    npz_rows = []

    for rate in rates:
        agg = {}
        for name in names:
            scene = scenes[name]
            for rep in range(args.reps):
                rng = np.random.default_rng(args.seed + 1000 * rep + int(rate * 10000))
                obs = observe(scene, sample_cells(scene, rate, rng, mode=args.sampling),
                              rng, sigma_db=args.shadow_sigma,
                              eirp_offset_db=args.eirp_offset)
                tau_fit = select_threshold(obs, scene)
                for method in args.methods.split(","):
                    t0 = time.time()
                    if method == "idw_pl":
                        res = reconstruct_idw(scene, obs, args.fixed_thr, space="pl")
                    elif method == "idw_excess":
                        res = reconstruct_idw(scene, obs, tau_fit, space="excess")
                    elif method == "idw_excess_fixed":
                        res = reconstruct_idw(scene, obs, args.fixed_thr, space="excess")
                    elif method == "idw_otsu":
                        res = reconstruct_idw(scene, obs, otsu_threshold(obs["excess"]),
                                              space="excess")
                    else:
                        raise ValueError(method)
                    sc = binary_scores(res["pred"], scene.obstructed, scene.valid)
                    sc["n_obs"] = int(len(obs["idx"]))
                    sc["n_valid"] = int(scene.valid.sum())
                    sc["tau"] = float(tau_fit)
                    sc["sec"] = round(time.time() - t0, 2)
                    agg.setdefault(method, {}).setdefault("f1", []).append(sc["f1"])
                    agg.setdefault(method, {}).setdefault("iou", []).append(sc["iou"])
                    agg.setdefault(method, {}).setdefault("acc", []).append(sc["acc"])
                    agg.setdefault(method, {}).setdefault("prec", []).append(sc["precision"])
                    agg.setdefault(method, {}).setdefault("rec", []).append(sc["recall"])
                    npz_rows.append(dict(city=name, rate=rate, method=method, rep=rep,
                                         **{k: sc[k] for k in ("f1", "iou", "acc",
                                                               "precision", "recall")}))
        out[rate] = {m: {k: float(np.mean(v)) for k, v in d.items()}
                     for m, d in agg.items()}
        print(f"--- rate {rate} ---")
        for m, d in out[rate].items():
            print(f"   {m:20s} F1={d['f1']:.4f} IoU={d['iou']:.4f} "
                  f"acc={d['acc']:.4f} P={d['prec']:.4f} R={d['rec']:.4f}")
    return out, npz_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--rates", default="0.01,0.03,0.05,0.10,0.20")
    ap.add_argument("--methods", default="idw_pl,idw_excess")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cities", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shadow-sigma", type=float, default=SHADOW_SIGMA_DB)
    ap.add_argument("--eirp-offset", type=float, default=0.0)
    ap.add_argument("--fixed-thr", type=float, default=6.0)
    ap.add_argument("--sampling", default="uniform",
                    choices=["uniform", "physics", "adaptive"])
    ap.add_argument("--tag", default="baseline")
    args = ap.parse_args()

    t0 = time.time()
    out, rows = run(args)
    print(f"\ntotal {time.time()-t0:.0f}s")
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"maps_{args.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "summary": {str(k): v for k, v in out.items()}},
                  f, ensure_ascii=False, indent=1)
    print("saved:", path)


if __name__ == "__main__":
    main()
