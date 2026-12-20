"""Evaluate trained occlusion-map generators: IDW baseline vs diffusion vs
physics-guided (DPS) diffusion, across sampling rates and strategies."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from diffusion2d import CondDiffusion                                # noqa: E402
from map_pipeline import (binary_scores, gmm_threshold, k2_eff_mask,   # noqa: E402
                          load_all, observe, otsu_threshold, physics_channels,
                          reconstruct_idw, sample_cells, select_threshold)
from run_maps_diff import TEST_CITIES, VARIANTS                      # noqa: E402

DATA = os.path.join(HERE, "data", "multicity_maps.npz")
RESULTS = os.path.join(HERE, "results")


def build(scene, rate, rep, seed, sampling, channels, sigma_db=4.3):
    rng = np.random.default_rng(seed)
    idx = sample_cells(scene, rate, rng, mode=sampling)
    obs = observe(scene, idx, rng, sigma_db=sigma_db)
    ph = physics_channels(scene, obs)
    full = {**ph, "valid": scene.valid.astype(np.float32)}
    cond = np.stack([full[c].astype(np.float32) for c in channels], axis=0)[None]
    exc = np.full(scene.grid * scene.grid, 0.0, dtype=np.float32)
    exc[idx] = obs["excess"]
    mask = np.zeros(scene.grid * scene.grid, dtype=np.float32)
    mask[idx] = 1.0
    return cond, obs, exc.reshape(scene.grid, scene.grid), mask.reshape(scene.grid, scene.grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--rates", default="0.002,0.01,0.05")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", default="0.0,0.2,0.4")
    ap.add_argument("--sdedit", default="0.2,0.45",
                    help="SDEdit start fractions (sampler warm-started from the "
                         "physics estimate instead of pure noise)")
    ap.add_argument("--n-samples", type=int, default=4,
                    help="Monte-Carlo samples averaged per map (diffusion)")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--sampling", default="uniform")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--cities", default=None)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--save-examples", type=int, default=0,
                    help="store this many example reconstructions for plotting")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, args.threads))

    scenes = load_all(DATA)
    channels = VARIANTS[args.variant]
    names = args.cities.split(",") if args.cities else TEST_CITIES
    names = [n for n in names if n in scenes]
    rates = [float(r) for r in args.rates.split(",")]
    gscales = [float(g) for g in args.guidance.split(",")]
    sde_fracs = [float(s) for s in args.sdedit.split(",") if float(s) > 0]

    model = CondDiffusion.load(args.model, device="cpu", base=args.base, depth=args.depth)
    print(f"loaded {args.model}")

    rows = []
    examples = {} if args.save_examples else None
    for name in names:
        sc = scenes[name]
        for rate in rates:
            for rep in range(args.reps):
                cond, obs, exc, mask = build(sc, rate, rep, args.seed + 37 * rep,
                                             args.sampling, channels)
                rec = {"city": name, "rate": rate, "rep": rep,
                       "n_obs": int(len(obs["idx"]))}
                # --- baselines ---
                tau = select_threshold(obs, sc)
                base = reconstruct_idw(sc, obs, tau, space="excess")
                s = binary_scores(base["pred"], sc.obstructed, sc.valid)
                rec["idw_physics_f1"] = s["f1"]; rec["idw_physics_iou"] = s["iou"]
                rec["idw_physics_bal"] = s["balanced_acc"]
                base_f = reconstruct_idw(sc, obs, 6.0, space="excess")
                s = binary_scores(base_f["pred"], sc.obstructed, sc.valid)
                rec["idw_fixed_f1"] = s["f1"]
                rec["idw_fixed_bal"] = s["balanced_acc"]
                rec["idw_fixed_iou"] = s["iou"]
                tau_ot = otsu_threshold(obs["excess"])
                base_o = reconstruct_idw(sc, obs, tau_ot, space="excess")
                s = binary_scores(base_o["pred"], sc.obstructed, sc.valid)
                rec["idw_otsu_f1"] = s["f1"]; rec["idw_otsu_tau"] = float(tau_ot)
                rec["idw_otsu_iou"] = s["iou"]
                rec["idw_otsu_bal"] = s["balanced_acc"]
                tau_gm = gmm_threshold(obs["excess"])
                base_g = reconstruct_idw(sc, obs, tau_gm, space="excess")
                s = binary_scores(base_g["pred"], sc.obstructed, sc.valid)
                rec["idw_gmm_f1"] = s["f1"]; rec["idw_gmm_tau"] = float(tau_gm)
                rec["idw_gmm_bal"] = s["balanced_acc"]; rec["idw_gmm_iou"] = s["iou"]
                rec["idw_oracle_tau"] = float(tau)
                rec["idw_oracle_f1"] = rec["idw_physics_f1"]
                rec["idw_oracle_bal"] = rec["idw_physics_bal"]
                rec["idw_oracle_iou"] = rec["idw_physics_iou"]
                # physics threshold on the interpolated field (no learning)
                ph = physics_channels(sc, obs)
                field = ph["excess_hat"]
                for thr in (6.0,):
                    pred = np.where(sc.valid, np.nan_to_num(field, nan=-99) > thr, False)
                    s = binary_scores(pred, sc.obstructed, sc.valid)
                    rec["physics_thr_f1"] = s["f1"]
                    rec["physics_thr_bal"] = s["balanced_acc"]
                bo = max(((binary_scores(np.where(sc.valid, np.nan_to_num(field, nan=-99) > t,
                                                 False), sc.obstructed, sc.valid)["f1"], t)
                          for t in np.arange(0.5, 30.1, 0.5)))
                rec["physics_thr_oracle_f1"] = float(bo[0])
                rec["physics_thr_oracle_tau"] = float(bo[1])
                # --- diffusion (no guidance), averaged over MC samples ---
                t0 = time.time()
                cin = np.repeat(cond, args.n_samples, axis=0)
                prob_all = model.ddim(cin, steps=args.steps, seed=rep)
                rec["diff_std_mean"] = float(np.mean(prob_all.std(axis=0)))
                prob = prob_all.mean(axis=0)
                s = binary_scores(prob > 0.5, sc.obstructed, sc.valid)
                rec["diff_f1"] = s["f1"]; rec["diff_iou"] = s["iou"]
                rec["diff_acc"] = s["acc"]; rec["diff_prec"] = s["precision"]
                rec["diff_rec"] = s["recall"]
                rec["diff_bal"] = s["balanced_acc"]
                rec["diff_sec"] = round(time.time() - t0, 1)
                s1 = binary_scores(prob_all[0] > 0.5, sc.obstructed, sc.valid)
                rec["diff_single_f1"] = s1["f1"]
                best = max(((binary_scores(prob > t, sc.obstructed, sc.valid)["f1"], t)
                            for t in np.arange(0.1, 0.91, 0.05)))
                rec["diff_oracle_f1"] = float(best[0])

                # --- SDEdit: start the sampler from the physics estimate ------
                x_init = ph["phys"]
                for frac in sde_fracs:
                    pa = model.ddim(np.repeat(cond, args.n_samples, axis=0),
                                    steps=args.steps, seed=rep,
                                    x_init=np.repeat(x_init[None], args.n_samples, 0),
                                    start_frac=frac).mean(axis=0)
                    ss = binary_scores(pa > 0.5, sc.obstructed, sc.valid)
                    rec[f"sde{frac}_f1"] = ss["f1"]; rec[f"sde{frac}_iou"] = ss["iou"]
                    rec[f"sde{frac}_acc"] = ss["acc"]
                    rec[f"sde{frac}_prec"] = ss["precision"]
                    rec[f"sde{frac}_rec"] = ss["recall"]
                    rec[f"sde{frac}_bal"] = ss["balanced_acc"]
                    bo = max(((binary_scores(pa > t, sc.obstructed, sc.valid)["f1"], t)
                              for t in np.arange(0.1, 0.91, 0.05)))
                    rec[f"sde{frac}_oracle_f1"] = float(bo[0])
                    prob = pa

                # --- guided diffusion (from noise, and from the physics estimate)
                for gs in gscales:
                    if gs <= 0:
                        continue
                    for frac in [0.0] + sde_fracs:
                        nJ = min(2, args.n_samples)
                        kw = dict(steps=args.steps, seed=rep, scale=gs, sigma_db=4.3)
                        if frac > 0:
                            kw.update(x_init=np.repeat(x_init[None], nJ, 0),
                                      start_frac=frac)
                        pg = model.ddim_guided(np.repeat(cond, nJ, axis=0), exc, mask,
                                               **kw).mean(axis=0)
                        key = f"dps{gs}" + (f"_sde{frac}" if frac > 0 else "")
                        sg = binary_scores(pg > 0.5, sc.obstructed, sc.valid)
                        rec[f"{key}_f1"] = sg["f1"]; rec[f"{key}_iou"] = sg["iou"]
                        rec[f"{key}_acc"] = sg["acc"]
                        rec[f"{key}_prec"] = sg["precision"]
                        rec[f"{key}_rec"] = sg["recall"]
                        rec[f"{key}_bal"] = sg["balanced_acc"]
                        bo = max(((binary_scores(pg > t, sc.obstructed, sc.valid)["f1"], t)
                                  for t in np.arange(0.1, 0.91, 0.05)))
                        rec[f"{key}_oracle_f1"] = float(bo[0])
                rows.append(rec)
                if examples is not None and len(examples) < args.save_examples \
                        and rep == 0:
                    examples[name] = {
                        "rate": rate, "true": sc.obstructed, "valid": sc.valid,
                        "prob": prob, "phys": ph["excess_hat"], "obs": mask,
                        "bldg": sc.bldg,
                        "dps": (pg if gscales and gscales[-1] > 0 else None),
                        "tx": sc.tx}
                print(f"  {name:26s} r={rate:<7} idw={rec['idw_physics_f1']:.3f} "
                      f"phys={rec['physics_thr_f1']:.3f} diff={rec['diff_f1']:.3f} "
                      f"dps={rec.get(f'dps{gscales[-1]}_f1', float('nan')):.3f}", flush=True)

    summary = {}
    for rate in rates:
        sel = [r for r in rows if r["rate"] == rate]
        summary[str(rate)] = {k: float(np.mean([r[k] for r in sel]))
                              for k in sel[0] if k not in ("city", "rate", "rep")}
    print("\n=== summary (mean over held-out cities) ===")
    s0 = summary[str(rates[0])]
    fixed = [k for k in ("idw_fixed_f1", "idw_otsu_f1", "idw_gmm_f1",
                         "idw_physics_f1", "physics_thr_f1", "diff_f1")
             if k in s0]
    fixed += [k for k in s0 if k.endswith("_f1") and k not in fixed
              and "oracle" not in k and "single" not in k]
    oracle = [k.replace("_f1", "_oracle_f1") for k in
              ("idw_physics_f1", "physics_thr_f1", "diff_f1")]
    oracle += [k for k in s0 if k.endswith("_oracle_f1") and k not in oracle]
    for title, keys in (("fixed / unsupervised threshold", fixed),
                        ("oracle (best) threshold", oracle)):
        print(f"\n-- {title} --")
        print("rate    " + "".join(f"{k.replace('_f1', ''):>15s}" for k in keys))
        for rate in rates:
            s = summary[str(rate)]
            print(f"{rate:<8}" + "".join(f"{s.get(k, float('nan')):15.4f}" for k in keys))
    bkeys = [k.replace("_f1", "_bal") for k in fixed
             if k.replace("_f1", "_bal") in s0]
    print("\n-- balanced accuracy --")
    print("rate    " + "".join(f"{k.replace('_bal', ''):>15s}" for k in bkeys))
    for rate in rates:
        s = summary[str(rate)]
        print(f"{rate:<8}" + "".join(f"{s.get(k, float('nan')):15.4f}" for k in bkeys))

    os.makedirs(RESULTS, exist_ok=True)
    path = args.out or os.path.join(RESULTS, f"maps_eval_{args.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "channels": list(channels),
                   "cities": names, "rows": rows, "summary": summary},
                  f, ensure_ascii=False, indent=1)
    print("saved:", path)
    if examples:
        ep = os.path.join(RESULTS, f"maps_examples_{args.tag}.npz")
        np.savez_compressed(ep, **{f"{k}__{kk}": vv for k, e in examples.items()
                                   for kk, vv in e.items() if vv is not None})
        print("examples:", ep)


if __name__ == "__main__":
    main()
