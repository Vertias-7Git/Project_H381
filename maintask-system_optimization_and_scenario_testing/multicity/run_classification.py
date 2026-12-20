"""Task 1 — environment state recognition on the 21 DeepMIMO cities.

Protocols
---------
geo   : within-city spatial-block split (36 blocks/city, disjoint by location)
city  : leave-N-cities-out (target cities never seen in training)

For each protocol we run the M0..M4 feature ablation with the prototype's
EnvNet + Focal loss + temperature calibration + FAR-constrained threshold.

Run:  python run_classification.py --protocol geo --models M0,M1,M2,M3,M4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
for p in (HERE, CODE):
    if p not in sys.path:
        sys.path.insert(0, p)

from features import CATALOG, build_feature_bank, matrix_from          # noqa: E402
from feature_engineering import RobustStandardizer                     # noqa: E402
from env_classifier import (classification_metrics, fit_temperature,      # noqa: E402
                            predict_ensemble_envnet, select_threshold,
                            softmax_np, train_envnet)

DATA = os.path.join(HERE, "data", "multicity_v1.npz")
RESULTS = os.path.join(HERE, "results")


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------

def make_splits(ds, protocol: str, seed: int = 2026, n_test_cities: int = 6,
                n_val_cities: int = 3):
    n = len(ds["label"])
    city = np.asarray(ds["city_id"])
    block = np.asarray(ds["geo_block"])
    rng = np.random.default_rng(seed)
    split = np.full(n, -1, dtype=np.int64)
    info = {}

    if protocol == "geo":
        for c in np.unique(city):
            m = city == c
            blocks = np.unique(block[m])
            rng.shuffle(blocks)
            nb = len(blocks)
            n_tr = max(1, int(round(0.70 * nb)))
            n_va = max(1, int(round(0.15 * nb)))
            for sid, bs in ((0, blocks[:n_tr]),
                            (1, blocks[n_tr:n_tr + n_va]),
                            (2, blocks[n_tr + n_va:])):
                if len(bs):
                    split[np.where(m & np.isin(block, bs))[0]] = sid
        if (split < 0).any():
            split[split < 0] = 0
    elif protocol == "city":
        cities = np.unique(city)
        rng.shuffle(cities)
        te, va = cities[:n_test_cities], cities[n_test_cities:n_test_cities + n_val_cities]
        info["test_cities"] = [str(c) for c in te]
        info["val_cities"] = [str(c) for c in va]
        split[np.isin(city, te)] = 2
        split[np.isin(city, va)] = 1
        split[split < 0] = 0
    elif protocol == "loo":
        raise ValueError("use leave_one_city_out() for LOO")
    else:
        raise ValueError(protocol)
    return split, info


def leave_one_city_out(ds, holdout: int, val_cities=(0, 1, 2)):
    city = np.asarray(ds["city_id"])
    split = np.zeros(len(city), dtype=np.int64)
    split[city == holdout] = 2
    others = [c for c in np.unique(city) if c != holdout][:3]
    split[np.isin(city, others)] = 1
    return split, {"holdout": int(holdout), "val": [int(c) for c in others]}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def build_arrays(bank, ds, names, std, idx, zero_csi=False):
    X = matrix_from(bank, names)
    if std is not None:
        X = std.transform(X)
    re = np.asarray(ds["csi_re"])[idx]
    im = np.asarray(ds["csi_im"])[idx]
    if zero_csi:
        re = np.zeros_like(re)
        im = np.zeros_like(im)
    return {
        "idx": idx,
        "X": X[idx],
        "band": np.zeros(len(idx), dtype=np.int64),
        "csi_re": re,
        "csi_im": im,
        "y": np.asarray(ds["label"])[idx].astype(np.int64),
    }


def run_model(bank, ds, names, idx_tr, idx_va, idx_te, seeds, epochs,
              verbose=True, zero_csi=False):
    std = RobustStandardizer().fit(matrix_from(bank, names)[idx_tr])
    arrays = {"train": build_arrays(bank, ds, names, std, idx_tr, zero_csi),
              "val": build_arrays(bank, ds, names, std, idx_va, zero_csi),
              "test": build_arrays(bank, ds, names, std, idx_te, zero_csi)}
    items = []
    for sd in seeds:
        res = train_envnet(arrays, names, seed=sd, epochs=epochs, verbose=verbose)
        model = res["model"]
        temp = fit_temperature(res["val_logits"], arrays["val"]["y"])
        items.append((model, temp))
    val_probs = predict_ensemble_envnet(items, arrays["val"])
    test_probs = predict_ensemble_envnet(items, arrays["test"])
    y_va, y_te = arrays["val"]["y"], arrays["test"]["y"]
    w = select_threshold(val_probs, y_va, far_target=0.10, criterion="f1")
    from env_classifier import decide_from_probs
    val_pred = decide_from_probs(val_probs, w["tau"])
    test_pred = decide_from_probs(test_probs, w["tau"])
    met = classification_metrics(y_te, test_pred, test_probs)
    met_val = classification_metrics(y_va, val_pred, val_probs)
    return {"working_point": w, "test": met, "val": met_val,
            "test_probs": test_probs, "test_y": y_te, "items": items,
            "arrays": arrays, "y_val": y_va, "val_probs": val_probs,
            "idx_te": idx_te}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--protocol", default="geo", choices=["geo", "city"])
    ap.add_argument("--models", default="M0,M1,M2,M3,M4")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", default="2026")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--zero-csi", action="store_true",
                    help="hide the CIR from the model (low-cost receiver setting)")
    ap.add_argument("--holdout", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, args.threads))

    ds = np.load(args.data, allow_pickle=False)
    y = np.asarray(ds["label"])
    print(f"loaded {args.data}: n={len(y)} classes={np.bincount(y)}")
    t0 = time.time()
    bank = build_feature_bank(ds)
    print(f"feature bank: {len(bank)} features in {time.time()-t0:.1f}s")

    if args.protocol == "loo":
        split, sinfo = leave_one_city_out(ds, args.holdout)
    else:
        split, sinfo = make_splits(ds, args.protocol)
    idx_tr, idx_va, idx_te = (np.where(split == i)[0] for i in (0, 1, 2))
    print("splits:", {i: int((split == i).sum()) for i in (0, 1, 2)}, sinfo)

    seeds = [int(s) for s in args.seeds.split(",")]
    report = {"protocol": args.protocol, "split_info": sinfo,
              "n_links": int(len(y)), "epochs": args.epochs, "seeds": seeds,
              "data": os.path.basename(args.data), "models": {}}

    for mname in args.models.split(","):
        names = CATALOG[mname]
        print(f"\n=== {mname} ({len(names)} features) ===")
        t1 = time.time()
        out = run_model(bank, ds, names, idx_tr, idx_va, idx_te, seeds, args.epochs,
                        zero_csi=args.zero_csi)
        t = out["test"]
        print(f"  {mname}: F1={t['f1_macro']:.4f} det={t['detection_rate']:.4f} "
              f"FAR={t['false_alarm_rate']:.4f} ECE={t.get('ece', float('nan')):.4f} "
              f"tau={out['working_point']['tau']:.3f} ({time.time()-t1:.0f}s)")
        report["models"][mname] = {
            "n_features": len(names), "features": list(names),
            "working_point": out["working_point"],
            "test": {k: v for k, v in t.items() if k != "confusion_matrix"},
            "test_confusion": t["confusion_matrix"],
            "val": {k: v for k, v in out["val"].items() if k != "confusion_matrix"},
            "sec": round(time.time() - t1, 1),
        }
        report["models"][mname]["test_confusion"] = t["confusion_matrix"]
        report["models"][mname]["per_city"] = per_city_metrics(
            np.asarray(ds["city_id"])[out["idx_te"]], y[out["idx_te"]],
            out["test_probs"], out["working_point"]["tau"])

    path = args.out or os.path.join(RESULTS, f"classification_{args.protocol}_{args.tag}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\nsaved:", path)


def per_city_metrics(city_te, y_te, test_probs, tau):
    from env_classifier import decide_from_probs
    from sklearn.metrics import f1_score
    pred = decide_from_probs(test_probs, tau)
    out = {}
    for c in np.unique(city_te):
        sel = city_te == c
        yt, yp = y_te[sel], pred[sel]
        is_risk = yt > 0
        out[str(int(c))] = {
            "n": int(sel.sum()),
            "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "accuracy": float((yt == yp).mean()),
            "detection_rate": float((yp[is_risk] > 0).mean()) if is_risk.any() else None,
            "false_alarm_rate": float((yp[~is_risk] > 0).mean()) if (~is_risk).any() else None,
        }
    return out


if __name__ == "__main__":
    main()
