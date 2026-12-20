"""Task 2 driver — single-station vs multi-station cooperative sensing on the
21 real DeepMIMO cities (3 co-located base stations per scene).

Models
------
serving    only the serving (strongest-RSRP) link, EnvNet
all-mean   mask-aware mean pooling over all visible links
fusion     CLS-attention fusion (SiteNet)

Robustness: non-serving links are dropped at random with probability p, which is
what happens when the UAV only hears part of the network.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
for p in (HERE, CODE):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import M2_FEATURES                                          # noqa: E402
from feature_engineering import RobustStandardizer, compute_feature_matrix  # noqa: E402
from env_classifier import (EnvNet, classification_metrics,             # noqa: E402
                            decide_from_probs, fit_temperature,
                            select_threshold, softmax_np, train_envnet)
from multi_station import MeanPoolNet, SiteNet, predict, train_multilink  # noqa: E402

DATA = os.path.join(HERE, "data", "multistation_v1.npz")
RESULTS = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--protocol", default="geo", choices=["geo", "city"])
    ap.add_argument("--dropouts", default="0.0,0.3,0.6")
    ap.add_argument("--drop-serving", default="0.0",
                    help="comma separated probabilities of losing the serving link itself")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (0 = leave the default)")
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(max(1, args.threads))

    ds = np.load(args.data, allow_pickle=False)
    y = ds["scene_label"].astype(np.int64)
    city = ds["city_id"]
    mask = ds["mask"].astype(bool)
    serving = ds["serving"].astype(np.int64)
    n_scenes, n_links, _ = ds["scalar"].shape
    print(f"scenes={n_scenes} links/scene={n_links} classes={np.bincount(y)} "
          f"visible={mask.sum(1).mean():.2f}")

    rng = np.random.default_rng(args.seed)
    if args.protocol == "geo":
        split = np.zeros(n_scenes, np.int64)
        for c in np.unique(city):
            m = np.where(city == c)[0]
            xy = np.stack([ds["rx_x"][m], ds["rx_y"][m]], axis=1)
            lo, hi = xy.min(0), xy.max(0) + 1e-6
            b = np.clip(((xy - lo) / (hi - lo) * 6).astype(int), 0, 5)
            bid = b[:, 1] * 6 + b[:, 0]
            perm = rng.permutation(np.unique(bid))
            n_tr = int(round(0.7 * len(perm)))
            n_va = int(round(0.15 * len(perm)))
            asg = {int(k): 0 for k in perm[:n_tr]}
            asg.update({int(k): 1 for k in perm[n_tr:n_tr + n_va]})
            asg.update({int(k): 2 for k in perm[n_tr + n_va:]})
            split[m] = [asg[int(v)] for v in bid]
        info = {"blocks_per_city": 36}
    else:
        cities = np.unique(city)
        rng.shuffle(cities)
        te, va = cities[:6], cities[6:9]
        split = np.zeros(n_scenes, np.int64)
        split[np.isin(city, va)] = 1
        split[np.isin(city, te)] = 2
        info = {"test_cities": [str(c) for c in te],
                "val_cities": [str(c) for c in va]}
    idx = {k: np.where(split == i)[0] for k, i in (("train", 0), ("val", 1), ("test", 2))}
    print("splits:", {k: len(v) for k, v in idx.items()}, info)

    flat = lambda a: a.reshape(-1, a.shape[-1])
    std = RobustStandardizer().fit(compute_feature_matrix(
        flat(ds["scalar"][idx["train"]]), flat(ds["csi_re"][idx["train"]]),
        flat(ds["csi_im"][idx["train"]]), M2_FEATURES))

    def prep(k, msk=None):
        ii = idx[k]
        X = compute_feature_matrix(flat(ds["scalar"][ii]), flat(ds["csi_re"][ii]),
                                   flat(ds["csi_im"][ii]), M2_FEATURES)
        X = std.transform(X).reshape(len(ii), n_links, -1)
        srv = np.clip(serving[ii], 0, n_links - 1)
        # station geometry relative to the serving station (city independent)
        pos = (ds["station_pos"][ii] - ds["station_pos"][ii][np.arange(len(ii)), srv][:, None, :])
        return {"X": X, "band": np.zeros((len(ii), n_links), np.int64),
                "csi_re": ds["csi_re"][ii], "csi_im": ds["csi_im"][ii],
                "mask": mask[ii] if msk is None else msk, "y": y[ii],
                "serving": srv, "station_pos": (pos / 100.0).astype(np.float32),
                "link_label": ds["link_label"][ii], "idx": ii}

    A = {k: prep(k) for k in idx}
    report = {"protocol": args.protocol, "split_info": info, "n_scenes": int(n_scenes),
              "rows": []}
    t_start = time.time()

    # ---------------- serving-link single-station model --------------------
    print("=== serving-link baseline ===", flush=True)
    singles = {k: serving_view(A[k]) for k in A}
    res_s = train_envnet(singles, M2_FEATURES, seed=args.seed,
                         epochs=args.epochs, verbose=True)
    temp_s = fit_temperature(res_s["val_logits"], singles["val"]["y"])
    wp_s = select_threshold(softmax_np(res_s["val_logits"], temp_s),
                            singles["val"]["y"], 0.10)
    print(f"  val F1={res_s['best_val_f1']:.4f} tau={wp_s['tau']:.3f}", flush=True)

    # ---------------- multi-link models ------------------------------------
    print("=== attention fusion ===", flush=True)
    base = EnvNet(n_features=len(M2_FEATURES))
    base.load_state_dict(res_s["model"].state_dict())
    fusion = SiteNet(copy.deepcopy(base), n_links=n_links)
    res_f = train_multilink(fusion, A, seed=args.seed, epochs=args.epochs)
    temp_f = fit_temperature(res_f["val_logits"], A["val"]["y"])
    wp_f = select_threshold(softmax_np(res_f["val_logits"], temp_f),
                            A["val"]["y"], 0.10)

    print("=== mean pooling ===", flush=True)
    meanp = MeanPoolNet(copy.deepcopy(base), n_links=n_links)
    res_m = train_multilink(meanp, A, seed=args.seed, epochs=args.epochs)
    temp_m = fit_temperature(res_m["val_logits"], A["val"]["y"])
    wp_m = select_threshold(softmax_np(res_m["val_logits"], temp_m),
                            A["val"]["y"], 0.10)

    results = []
    drop_serving = [float(x) for x in args.drop_serving.split(",")]
    for p_ds in drop_serving:
      for p_drop in [float(x) for x in args.dropouts.split(",")]:
        drng = np.random.default_rng(999 + int(p_drop * 100) + 7 * int(p_ds * 100))
        msk = mask[idx["test"]].copy()
        rows_i = np.arange(len(msk))
        srv = A["test"]["serving"]
        if p_drop > 0:
            drop = drng.random(msk.shape) < p_drop
            keep = np.zeros_like(msk)
            keep[rows_i, srv] = True
            msk = msk & (~drop | keep)
        if p_ds > 0:
            lose = drng.random(len(msk)) < p_ds
            msk[rows_i[lose], srv[lose]] = False
        msk = np.where(msk.any(1, keepdims=True), msk, mask[idx["test"]])
        row = {"dropout": p_drop, "drop_serving": p_ds,
               "visible": float(msk.sum(1).mean()),
               "serving_seen": float(msk[rows_i, srv].mean())}
        v = serving_view(A["test"], msk)
        probs = softmax_np(_fwd(res_s["model"], v), temp_s)
        row["serving"] = classification_metrics(v["y"], decide_from_probs(probs, wp_s["tau"]), probs)
        for nm, (m, t, wp) in (("all_mean", (res_m["model"], temp_m, wp_m)),
                               ("fusion", (res_f["model"], temp_f, wp_f))):
            lg, _ = predict(m, A["test"], mask=msk)
            probs = softmax_np(lg, t)
            row[nm] = classification_metrics(A["test"]["y"],
                                             decide_from_probs(probs, wp["tau"]), probs)
        results.append(row)
        print(f"  p_link={p_drop} p_serv={p_ds}: visible={row['visible']:.2f} "
              f"serving_seen={row['serving_seen']:.2f} "
              f"serving F1={row['serving']['f1_macro']:.4f} "
              f"mean F1={row['all_mean']['f1_macro']:.4f} "
              f"fusion F1={row['fusion']['f1_macro']:.4f}", flush=True)

    report["rows"] = results
    report["val_f1"] = {"serving": res_s["best_val_f1"], "fusion": res_f["best_val_f1"],
                        "all_mean": res_m["best_val_f1"]}
    report["timing_sec"] = round(time.time() - t_start, 1)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"multistation_{args.protocol}_{args.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=float)
    print("saved:", path)
    print("val F1:", report["val_f1"])


def serving_view(a, msk=None):
    rows = np.arange(len(a["y"]))
    m = a["mask"] if msk is None else msk
    srv = a["serving"]
    ok = m[rows, srv]
    srv = np.where(ok, srv, np.argmax(m, axis=1))
    return {"X": a["X"][rows, srv], "band": a["band"][rows, srv],
            "csi_re": a["csi_re"][rows, srv], "csi_im": a["csi_im"][rows, srv],
            "y": a["y"]}


def _fwd(model, a):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(a["y"]), 2048):
            sl = slice(i, i + 2048)
            out.append(model(
                torch.as_tensor(a["X"][sl], dtype=torch.float32),
                torch.as_tensor(a["band"][sl], dtype=torch.long),
                torch.as_tensor(a["csi_re"][sl], dtype=torch.float32),
                torch.as_tensor(a["csi_im"][sl], dtype=torch.float32)).numpy())
    return np.concatenate(out, 0)


if __name__ == "__main__":
    main()
