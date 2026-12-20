"""How separable are the three classes, and which physics descriptor does it?

Computes one-vs-rest AUC and mutual information for every feature in the bank on
the 21-city dataset.  Cheap (no network training) and it is what justifies the
M3/M4 feature groups of the ablation.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import build_feature_bank                                   # noqa: E402

DATA = os.path.join(HERE, "data", "multicity_v1.npz")
RESULTS = os.path.join(HERE, "results")


def main():
    ds = np.load(DATA, allow_pickle=False)
    y = np.asarray(ds["label"])
    idx = np.random.default_rng(0).choice(len(y), size=min(30000, len(y)), replace=False)
    bank = build_feature_bank(ds, index=idx)
    y = y[idx]

    from sklearn.metrics import roc_auc_score
    from sklearn.feature_selection import mutual_info_classif

    names = [k for k in bank if bank[k].shape[0] == len(y)]
    X = np.stack([bank[k] for k in names], axis=1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mi = mutual_info_classif(X, y, random_state=0, n_neighbors=5)

    pairs = [("normal", "obstacle", (0, 1)), ("normal", "interference", (0, 2)),
             ("obstacle", "interference", (1, 2))]
    rows = []
    for i, n in enumerate(names):
        row = {"feature": n, "mi": float(mi[i])}
        for a, b, (ca, cb) in pairs:
            m = (y == ca) | (y == cb)
            v = X[m, i]
            t = (y[m] == cb).astype(int)
            try:
                auc = roc_auc_score(t, v)
            except Exception:
                auc = float("nan")
            row[f"auc_{a[:3]}_vs_{b[:3]}"] = float(max(auc, 1 - auc))
        rows.append(row)

    rows.sort(key=lambda r: -max(r["auc_nor_vs_obs"], r["auc_nor_vs_int"]))
    print(f"{'feature':24s} {'MI':>7s} {'n-o':>7s} {'n-i':>7s} {'o-i':>7s}")
    for r in rows[:24]:
        print(f"{r['feature']:24s} {r['mi']:7.4f} {r['auc_nor_vs_obs']:7.3f} "
              f"{r['auc_nor_vs_int']:7.3f} {r['auc_obs_vs_int']:7.3f}")
    os.makedirs(RESULTS, exist_ok=True)
    p = os.path.join(RESULTS, "feature_separability.json")
    json.dump(rows, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved:", p)


if __name__ == "__main__":
    main()
