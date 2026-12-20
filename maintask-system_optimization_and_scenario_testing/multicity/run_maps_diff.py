"""Task 3 driver — physics-conditioned diffusion prior for occlusion maps.

Protocol: leave-cities-out.  The generative prior is trained on the
measurement/ground-truth pairs of 17 cities and evaluated on 4 cities it has
never seen, at several sampling rates.  The measurement operator (how many cells
were observed and where) changes between training and test, but the network is
reused unchanged - only the conditioning tensor is rebuilt, which is the
"training-free operator swap" property.

Run:  python run_maps_diff.py --variant full --tag full
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from diffusion2d import CondDiffusion, make_cond                     # noqa: E402
from map_pipeline import (SHADOW_SIGMA_DB, binary_scores, load_all,  # noqa: E402
                          observe, physics_channels, reconstruct_idw,
                          sample_cells, select_threshold)

DATA = os.path.join(HERE, "data", "multicity_maps.npz")
RESULTS = os.path.join(HERE, "results")

TEST_CITIES = ["city_16_sanfrancisco_3p5", "city_18_denver_3p5",
               "city_13_columbus_3p5", "city_5_philadelphia_3p5"]

VARIANTS = {
    # name        channels used
    "full":    ("obs_mask", "obs_val", "phys", "k2", "valid"),
    "nophys":  ("obs_mask", "obs_val", "valid"),
    "physonly": ("phys", "k2", "valid"),
}


def realization(scene, rate, rep, seed, sampling="uniform", sigma_db=SHADOW_SIGMA_DB,
                channels=VARIANTS["full"]):
    rng = np.random.default_rng(seed)
    idx = sample_cells(scene, rate, rng, mode=sampling)
    obs = observe(scene, idx, rng, sigma_db=sigma_db)
    ph = physics_channels(scene, obs)
    full = {**ph, "valid": scene.valid.astype(np.float32)}
    cond = np.stack([full[c].astype(np.float32) for c in channels], axis=0)
    y = np.where(scene.valid, 2.0 * scene.obstructed - 1.0, 0.0).astype(np.float32)
    return cond, y[None], scene


def gather(scenes, names, rates, reps, seed0, sampling="uniform", channels=None):
    channels = channels or VARIANTS["full"]
    C, Y, tag = [], [], []
    for i, n in enumerate(names):
        sc = scenes[n]
        for r_i, r in enumerate(rates):
            for rep in range(reps):
                c, y, _ = realization(sc, r, rep, seed0 + 137 * i + 17 * rep,
                                      sampling, channels=channels)
                C.append(c); Y.append(y); tag.append((n, r, rep))
    return np.stack(C), np.stack(Y), tag


def evaluate(model, scenes, names, rates, reps, seed0, steps, channels,
             sampling="uniform", n_samples=1):
    out = {}
    for n in names:
        sc = scenes[n]
        for r in rates:
            rows = []
            for rep in range(reps):
                c, y, _ = realization(sc, r, rep, seed0 + 911 * rep, sampling,
                                      channels=channels)
                cin = np.repeat(c[None], n_samples, axis=0)
                prob = model.ddim(cin, steps=steps, seed=rep)[0]
                pred05 = prob > 0.5
                sc_row = binary_scores(pred05, sc.obstructed, sc.valid)
                # oracle threshold on the predicted probability map
                best = (-1, 0.5)
                for t in np.arange(0.1, 0.91, 0.05):
                    f1 = binary_scores(prob > t, sc.obstructed, sc.valid)["f1"]
                    if f1 > best[0]:
                        best = (f1, float(t))
                sc_row["f1_oracle"] = best[0]
                sc_row["tau_oracle"] = best[1]
                # physics baseline on the same observations
                rng = np.random.default_rng(seed0 + 911 * rep)
                idx = sample_cells(sc, r, rng, mode=sampling)
                obs = observe(sc, idx, rng)
                base = reconstruct_idw(sc, obs, 6.0, space="excess")
                sc_row["idw_f1"] = binary_scores(base["pred"], sc.obstructed,
                                                 sc.valid)["f1"]
                sc_row["city"] = n
                sc_row["rate"] = r
                rows.append(sc_row)
            out.setdefault(str(r), []).append({
                k: float(np.mean([x[k] for x in rows]))
                for k in ("f1", "iou", "acc", "precision", "recall",
                          "f1_oracle", "idw_f1")})
            out[str(r)][-1]["city"] = n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--rates", default="0.002,0.005,0.01,0.03,0.08")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--test-reps", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop", type=int, default=0,
                    help="train on random crop x crop patches (0 = full map)")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0,
                    help="optionally cap the number of training realisations")
    ap.add_argument("--sampling", default="uniform")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--train-cities", default=None,
                    help="comma separated; default = all except TEST_CITIES")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, args.threads))

    scenes = load_all(args.data)
    channels = VARIANTS[args.variant]
    if args.train_cities:
        train_names = args.train_cities.split(",")
    else:
        train_names = [n for n in sorted(scenes) if n not in TEST_CITIES]
    test_names = [n for n in sorted(scenes) if n not in train_names]
    rates = [float(r) for r in args.rates.split(",")]
    tag = args.tag or f"{args.variant}_{args.sampling}"

    print(f"variant={args.variant} channels={channels}")
    print(f"train cities: {len(train_names)}  test cities: {test_names}")
    t0 = time.time()
    C, Y, _ = gather(scenes, train_names, rates, args.reps, args.seed, args.sampling,
                     channels)
    if args.max_train and len(Y) > args.max_train:
        sel = np.random.default_rng(0).choice(len(Y), args.max_train, replace=False)
        C, Y = C[sel], Y[sel]
    print(f"training stack {C.shape} ({time.time()-t0:.0f}s)")

    model = CondDiffusion(T=200, device="cpu", base=args.base, depth=args.depth,
                          n_cond=len(channels))
    # loss weight: only care about covered cells
    if "valid" in channels:
        vch = C[:, list(channels).index("valid")][:, None].astype(np.float32)
    else:
        vch = np.ones_like(Y)
    w = np.maximum(vch, 0.0)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(Y))
    n_val = max(16, len(Y) // 10)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    model.train_model(C[tr_idx], Y[tr_idx], epochs=args.epochs, batch_size=args.batch,
                      lr=args.lr, val=(C[va_idx], Y[va_idx]), weight=w[tr_idx],
                      crop=(args.crop or None))
    model.save(os.path.join(HERE, "models", f"diff_{tag}.pt"))

    res = evaluate(model, scenes, test_names, rates, args.test_reps, args.seed,
                   args.steps, channels, args.sampling)
    print("\n=== occlusion-map reconstruction (held-out cities) ===")
    for r in rates:
        rows = res[str(r)]
        f1 = np.mean([x["f1"] for x in rows])
        iou = np.mean([x["iou"] for x in rows])
        idw = np.mean([x["idw_f1"] for x in rows])
        f1o = np.mean([x["f1_oracle"] for x in rows])
        print(f"  rate={r:<7} diffusion F1={f1:.4f} IoU={iou:.4f} | "
              f"IDW-physics F1={idw:.4f} | oracle-thr F1={f1o:.4f}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"maps_diff_{tag}.json")
    summary = {r: {k: float(np.mean([x[k] for x in res[r]]))
                   for k in ("f1", "iou", "acc", "precision", "recall",
                             "f1_oracle", "idw_f1")} for r in res}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "channels": list(channels),
                   "train_cities": train_names, "test_cities": test_names,
                   "results": res, "summary": summary},
                  f, ensure_ascii=False, indent=1)
    print("saved:", path)


if __name__ == "__main__":
    main()
