"""Task 3c - obstacle footprint from angle-localised interaction points.

Rasterises the interaction points produced by ``build_obstacle_evidence.py``
into the same 128x128 grid as every other map, thresholds the evidence with the
label-free Otsu rule and scores it against the ray-traced building footprint.

Rules compared
--------------
all1      predict "building everywhere"                      (degenerate reference)
evid_1bs  evidence from the serving station only
evid_3bs  evidence from all three stations
evid_3bs+dilate  3 stations + binary closing (walls -> footprints)

The points can be subsampled *by link* at a given rate, which reproduces a
sparse measurement budget (0.5 % / 2 % / 8 % of links).

Writes results/obstacle_evidence.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_pipeline import binary_scores, otsu_threshold                  # noqa: E402

# slim 版：原脚本从 run_obstacle_multi.py 导入这两个常量（该脚本属于本报告
# 未收录的"13 通道扩散重建建筑足迹"实验）。这里就地定义，取值与报告一致：
# 4 个留出城市（与 run_maps_diff.TEST_CITIES 相同），每城 3 个基站。
TEST_CITIES = ["city_16_sanfrancisco_3p5", "city_18_denver_3p5",
               "city_13_columbus_3p5", "city_5_philadelphia_3p5"]
N_BS = 3

MAPS = os.path.join(HERE, "data", "multicity_maps.npz")
EVID = os.path.join(HERE, "data", "obstacle_evidence.npz")
RESULTS = os.path.join(HERE, "results")


def rasterise(xy, w, lo, hi, G, sigma_m):
    """Weighted, Gaussian-smoothed accumulation of points onto a G x G grid."""
    from scipy.ndimage import gaussian_filter
    cell = np.clip(((xy - lo) / (hi - lo) * G).astype(np.int64), 0, G - 1)
    flat = cell[:, 1] * G + cell[:, 0]
    acc = np.zeros(G * G)
    np.add.at(acc, flat, w)
    acc = acc.reshape(G, G)
    cell_m = (hi[0] - lo[0]) / G
    sig = max(0.6, sigma_m / cell_m)
    out = gaussian_filter(acc, sig)
    return out / max(out.max(), 1e-12)


def close(pred, it=1):
    from scipy.ndimage import binary_closing, binary_dilation
    st = np.ones((3, 3), bool)
    p = pred
    for _ in range(it):
        p = binary_dilation(p, st)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default="0.005,0.02,0.08")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--cities", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="evidence")
    args = ap.parse_args()

    meta = json.load(open(MAPS.replace(".npz", "_meta.json"), encoding="utf-8"))
    bbox = {m["city"]: m["bbox"] for m in meta["cities"]}
    maps = np.load(MAPS, allow_pickle=False)
    ev = np.load(EVID, allow_pickle=False)
    names = [c.strip() for c in args.cities.split(",")] if args.cities else TEST_CITIES
    rates = [float(r) for r in args.rates.split(",")]
    G = int(meta["grid"])

    rows = []
    for name in names:
        bldg = maps[f"{name}__bldg"] > 0.5
        m_all = np.ones_like(bldg, bool)
        lo = np.array(bbox[name][:2], dtype=np.float64)
        hi = np.array(bbox[name][2:], dtype=np.float64)
        xy = ev[f"{name}__ip_xy"].astype(np.float64)
        w = ev[f"{name}__ip_w"].astype(np.float64)
        ts = ev[f"{name}__ip_t"]
        lin = ev[f"{name}__ip_lin"]

        def score(pred, tag, rate, rep):
            s = binary_scores(pred, bldg, m_all)
            rows.append({"city": name, "rule": tag, "rate": rate, "rep": rep,
                         **{m: float(s[m]) for m in ("f1", "balanced_acc", "iou", "mcc")}})
            return s

        base = score(np.ones_like(bldg), "all1", -1.0, 0)
        # full evidence, every station
        for k, sel in (("evid_1bs", ts == 0), ("evid_3bs", np.ones(len(xy), bool)),
                       ("evid_2bs", ts < 2)):
            f = rasterise(xy[sel], w[sel], lo, hi, G, args.sigma)
            tau = otsu_threshold(f.ravel())
            p = f > tau
            s = score(p, k, -1.0, 0)
            pd = close(p, 2)
            sd = score(pd, k + "+dilate", -1.0, 0)
            print(f"  {name:26s} {k:16s} F1={s['f1']:.4f} bal={s['balanced_acc']:.4f} "
                  f"| dilated F1={sd['f1']:.4f} bal={sd['balanced_acc']:.4f} "
                  f"(tau={tau:.4g})", flush=True)
        # measurement-budget study: keep only links observed at this rate
        all_lin = np.unique(lin)
        for r in rates:
            for rep in range(args.reps):
                rng = np.random.default_rng(args.seed + 101 * rep)
                keep = all_lin[rng.random(len(all_lin)) < r]
                sel = np.isin(lin, keep)
                f = rasterise(xy[sel], w[sel], lo, hi, G, args.sigma)
                tau = otsu_threshold(f.ravel())
                p = f > tau
                score(p, "evid_sparse", r, rep)
                score(close(p, 2), "evid_sparse+dilate", r, rep)
        print(f"  {name:26s} done ({len(rows)} rows)", flush=True)

    print("\n=== obstacle footprint from interaction points (held-out cities) ===")
    print(f"{'rule':22s}{'rate':>8s}{'F1':>8s}{'bal':>8s}{'MCC':>8s}")
    summary = {}
    for rule in sorted({r["rule"] for r in rows}):
        for rate in sorted({r["rate"] for r in rows if r["rule"] == rule}):
            sel = [r for r in rows if r["rule"] == rule and r["rate"] == rate]
            v = {m: float(np.mean([x[m] for x in sel]))
                 for m in ("f1", "balanced_acc", "iou", "mcc")}
            summary[f"{rule}@{rate}"] = v
            print(f"{rule:22s}{rate:>8} {v['f1']:7.4f} {v['balanced_acc']:7.4f} {v['mcc']:7.4f}")
    os.makedirs(RESULTS, exist_ok=True)
    p = os.path.join(RESULTS, f"obstacle_{args.tag}.json")
    json.dump({"config": vars(args), "rows": rows, "summary": summary},
              open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", p)


if __name__ == "__main__":
    main()
