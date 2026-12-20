"""Figures for the multi-city DeepMIMO experiment round."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RESULTS = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

CLR = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
BAD = "#D9D9D9"          # NaN / 无有效接收点的统一底色
PHYS_VMIN, PHYS_VMAX = -10.0, 75.0   # 超额路损色标（dB），三行共用，便于共用色标


def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def city_short(scene: str) -> str:
    """'city_13_columbus_3p5' -> 'Columbus'，'asu_campus_3p5' -> 'ASU campus'。"""
    n = re.sub(r"_3p5$", "", scene)
    n = re.sub(r"^city_\d+_", "", n).replace("_", " ").strip()
    if n.lower().startswith("asu"):
        return "ASU campus"
    return " ".join(w.capitalize() for w in n.split())


def city_name_map():
    """meta 的 cities 列表是字母序，`per_city` 的下标就是它 —— 转成可读城市名。"""
    p = os.path.join(HERE, "data", "multicity_v1_meta.json")
    if not os.path.exists(p):
        return {}
    cities = json.load(open(p, encoding="utf-8"))["cities"]
    return {str(i): city_short(c) for i, c in enumerate(cities)}


def fig_classification(save=True):
    geo = load("classification_geo_v1.json")
    city = load("classification_city_v1.json")
    lgeo = load("classification_geo_L.json")
    lcity = load("classification_city_L.json")
    if geo is None and city is None and lgeo is None:
        print("no classification results yet")
        return
    groups = [("geo (same cities)", geo, CLR[0]),
              ("city (unseen cities)", city, CLR[1])]
    models = ["M0", "M1", "M2", "M3", "M4"]
    mm = ["M0", "M1", "M2", "M3", "M4"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    x = np.arange(len(mm)); w = 0.36
    for ax, key, title, ylim in (
            (axes[0], "f1_macro", "macro F1 (full feature sets)", (0.5, 1.0)),
            (axes[1], "false_alarm_rate", "false alarm rate", (0.0, 0.12))):
        for i, (tag, rep, col) in enumerate(groups):
            if rep is None:
                continue
            vals = [rep["models"][m]["test"][key] if m in rep["models"] else 0
                    for m in mm]
            ax.bar(x + (i - 0.5) * w, vals, w, label=tag, color=col)
        ax.set_xticks(x); ax.set_xticklabels(mm)
        ax.set_title(title); ax.set_ylim(*ylim); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    # low-cost receiver panel
    ax = axes[2]
    lab = ["L0", "L1", "L2"]
    xx = np.arange(3)
    bw = 0.2
    slots = [(lgeo, "geo", CLR[0], -1.5 * bw), (lcity, "city", CLR[1], -0.5 * bw)]
    for rep, tag, col, off in slots:
        if rep is None:
            continue
        ax.bar(xx + off, [rep["models"][m]["test"]["f1_macro"] if m in rep["models"]
                          else 0 for m in lab], bw, label=f"{tag}: F1", color=col)
    for rep, tag, col, off in slots:
        if rep is None:
            continue
        ax.bar(xx + off + 2 * bw,
               [rep["models"][m]["test"]["recall_interference"] if m in rep["models"]
                else 0 for m in lab], bw, label=f"{tag}: interference recall",
               color=col, hatch="//", alpha=0.85)
    ax.set_xticks(xx)
    ax.set_xticklabels(["L0\n4 raw\n(no SINR)", "L1\n+ geometry", "L2\n+ SINR"],
                       fontsize=8)
    ax.set_ylim(0, 1.15); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=6, ncol=2, loc="lower center")
    ax.set_title("low-cost receiver (CSI zeroed)")
    # feature-count trade-off
    ax = axes[3]
    for tag, rep, col, mk in (("geo", geo, CLR[0], "o"), ("city", city, CLR[1], "s")):
        if rep is None:
            continue
        xs = [rep["models"][m]["n_features"] for m in mm if m in rep["models"]]
        ys = [rep["models"][m]["test"]["f1_macro"] for m in mm if m in rep["models"]]
        ax.plot(xs, ys, mk + "-", color=col, label=tag)
        for m, xv, yv in zip(mm, xs, ys):
            ax.annotate(m, (xv, yv), textcoords="offset points", xytext=(3, 3),
                        fontsize=7)
    ax.set_xlabel("number of features"); ax.set_ylabel("macro F1")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("cost / accuracy trade-off")
    fig.suptitle("Environment-state recognition on 21 DeepMIMO city scenes (109 800 links)")
    fig.tight_layout()
    if save:
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "classification_ablation.png"), dpi=160)
    return fig


def fig_per_city(save=True):
    """逐城市结果：只看 F1 会漏掉信息 —— 跨城的代价几乎全落在虚警率上，
    所以并排给出宏 F1 与虚警率两栏，并标出样本数。"""
    rep = load("classification_city_v1.json")
    if rep is None:
        return
    model = "M4" if "M4" in rep["models"] else sorted(rep["models"])[-1]
    pc = rep["models"][model].get("per_city", {})
    if not pc:
        return
    names = city_name_map()
    rows = sorted(pc.items(), key=lambda kv: kv[1]["f1_macro"])
    labels = [names.get(k, f"city {k}") for k, _ in rows]
    f1 = [v["f1_macro"] for _, v in rows]
    far = [v["false_alarm_rate"] for _, v in rows]
    ns = [v["n"] for _, v in rows]
    overall = rep["models"][model]["test"]["f1_macro"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(rows))

    ax = axes[0]
    colors = ["#C44E52" if v == min(f1) else CLR[0] for v in f1]
    ax.bar(x, f1, 0.62, color=colors)
    ax.axhline(overall, color="#333", lw=1.0, ls="--",
               label=f"all 6 cities pooled: {overall:.4f}")
    for xi, v in zip(x, f1):
        ax.text(xi, v + 0.0015, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_ylim(0.96, 1.0045)
    ax.set_ylabel("macro F1")
    ax.set_title(f"macro F1 by city, model {model}", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(x, [f * 100 for f in far], 0.62, color=["#C44E52" if f == max(far)
                                                   else CLR[1] for f in far])
    for xi, v in zip(x, far):
        ax.text(xi, v * 100 + 0.035, f"{v*100:.2f} %", ha="center", fontsize=8)
    ax.set_ylim(0, max(far) * 100 * 1.30)
    ax.set_ylabel("false-alarm rate / %")
    ax.set_title("risk false-alarm rate by city (same run)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels, ns)],
                           fontsize=8.5)

    fig.suptitle("Cross-city generalisation, model %s (6 cities never seen in training)"
                 % model, fontsize=11)
    fig.tight_layout()
    if save:
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "classification_per_city.png"), dpi=170)
    return fig


def fig_maps(save=True):
    """遮挡图重建随观测率的变化。

    原先把 summary 里所有 `*_f1` 字段（20 条）全画进来、却只有 6 种颜色，
    图例与曲线无法对应。这里只保留 6 条有代表性的曲线，并把扩散侧与
    无监督插值基线之间的差距用阴影标出。
    """
    ev = load("maps_eval_full.json")
    if ev is None:
        print("no map eval results yet")
        return
    summary = ev["summary"]
    rates = sorted((float(r) for r in summary), key=lambda v: v)
    xs = np.array(rates)

    series = [
        ("diff_f1", "diffusion from noise", "#C44E52", "-"),
        ("sde0.15_f1", "diffusion + SDEdit warm start", "#DD8452", "-"),
        ("dps0.3_sde0.15_f1", "diffusion + DPS guidance + SDEdit", "#8172B3", "-"),
        ("idw_fixed_f1", "IDW path loss (fixed 6 dB)", "#55A868", "-"),
        ("idw_gmm_f1", "IDW excess loss + GMM threshold (unsupervised)",
         "#4C72B0", "-"),
        ("idw_physics_f1", "IDW excess loss, label-fitted threshold (upper bound)",
         "#7F7F7F", "--"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for key, lab, col, ls in series:
        ys = [summary[str(r)].get(key, np.nan) for r in rates]
        # 末点数值写进图例，避免端点标注互相压字
        ax.plot(xs, ys, "o" + ls, color=col, lw=1.8, ms=5,
                label=f"{lab}  —  {ys[-1]:.3f}")

    # 扩散侧与无监督插值之间的差距
    d_lo = np.array([summary[str(r)].get("diff_f1", np.nan) for r in rates])
    d_hi = np.array([summary[str(r)].get("idw_gmm_f1", np.nan) for r in rates])
    if np.all(np.isfinite(d_lo)) and np.all(np.isfinite(d_hi)):
        ax.fill_between(xs, d_lo, d_hi, color="#C44E52", alpha=0.07, lw=0)
        ax.text(xs[1], (d_lo[1] + d_hi[1]) / 2,
                "diffusion is %.2f F1 below\nan unsupervised interpolator"
                % (d_hi[1] - d_lo[1]), fontsize=8, color="#8A2E31", ha="center")

    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r*100:g} %" for r in xs])
    ax.set_xlim(xs[0] / 1.7, xs[-1] * 1.18)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.set_xlabel("sampling rate per station")
    ax.set_ylabel("occlusion-map F1")
    ax.grid(alpha=0.3, which="major")
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.155),
              ncol=2, frameon=False, title="value shown = F1 at 5 % sampling",
              title_fontsize=8)
    ax.set_title("Occlusion-map reconstruction on unseen cities\n"
                 "(4 held-out cities x 2 repeats; every method scored on the "
                 "same measurements)", fontsize=10)
    fig.tight_layout()
    if save:
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "maps_sampling_curve.png"), dpi=170)
    return fig


def fig_maps_qualitative(save=True):
    """遮挡图重建的定性对比。

    与初版相比做了四处修正：
      1. 初版用 `gray_r` 画「LoS」「无接收点」「未知」，三者都偏白，读者无法
         区分；这里改成三值显式着色（白 = LoS，黑 = 遮挡，灰 = 无接收点）。
      2. 叠加红框标出被观测到的格点，让「证据只有这么多」可被直接看见。
      3. 列标题写清每列的实际含义。注意 examples 里存的 `prob` 通道是
         **SDEdit 暖启动**（start_frac = 0.15）的结果，不是「从噪声采样」，
         初版把它标成 "diffusion prior" 不准确。
      4. 三行是**不同观测率**（`--save-examples` 按遇到顺序保存，不保证同率），
         因此把观测率与测点数写进行标签，并在总标题里提示只能纵向比列、不能
         横向比行。物理路损场改用统一色标（PHYS_VMIN/VMAX）以便共用一根色标。
    """
    p = os.path.join(RESULTS, "maps_examples_full.npz")
    if not os.path.exists(p):
        print("no map examples yet")
        return
    d = np.load(p, allow_pickle=False)
    cities = sorted({k.split("__")[0] for k in d.files})[:3]

    cmap_bin = matplotlib.colors.ListedColormap(["#FFFFFF", "#1A1A1A"]) \
        .with_extremes(bad=BAD)
    cmap_pl = matplotlib.colormaps["magma"].with_extremes(bad=BAD)
    cmap_p = matplotlib.colormaps["viridis"].with_extremes(bad=BAD)

    nrow, ncol = len(cities), 4
    fig = plt.figure(figsize=(3.4 * ncol + 1.5, 3.7 * nrow))
    gs = fig.add_gridspec(nrow, ncol)
    ax_grid = [[fig.add_subplot(gs[r, c]) for c in range(ncol)]
               for r in range(nrow)]
    # 两根色标各用独立坐标轴，避免与网格的 subplots_adjust 相互挤压
    cax_pl = fig.add_axes([0.855, 0.075, 0.013, 0.775])
    cax_p = fig.add_axes([0.912, 0.075, 0.013, 0.775])

    titles = ["ray-traced truth\nLoS / occluded / no receiver",
              "physics estimate\nIDW excess loss",
              "diffusion + SDEdit\n(warm-started from col. 2)",
              "diffusion + DPS guidance\n+ SDEdit"]

    pl_im = p_im = None
    for r, city in enumerate(cities):
        valid = d[f"{city}__valid"].astype(bool)
        truth = d[f"{city}__true"].astype(float)
        phys = d[f"{city}__phys"]
        prob = d[f"{city}__prob"]
        dps = d[f"{city}__dps"]
        obs = d[f"{city}__obs"]
        rate = float(d[f"{city}__rate"])
        n_obs = int((obs > 0).sum())

        masked = lambda a: np.where(valid, a, np.nan)  # noqa: E731
        occl = valid & (truth > 0.5)
        los = valid & ~(truth > 0.5)
        panels = [
            (masked(truth), dict(cmap=cmap_bin, vmin=0, vmax=1),
             f"occluded {occl.sum() / max(valid.sum(), 1):.0%}"),
            (masked(phys), dict(cmap=cmap_pl, vmin=PHYS_VMIN, vmax=PHYS_VMAX),
             f"LoS {np.nanmean(phys[los]):.0f} dB / "
             f"occl. {np.nanmean(phys[occl]):.0f} dB"),
            (masked(prob), dict(cmap=cmap_p, vmin=0, vmax=1),
             f"mean p = {prob[valid].mean():.2f}"),
            (masked(dps), dict(cmap=cmap_p, vmin=0, vmax=1),
             f"mean p = {dps[valid].mean():.2f}"),
        ]
        for c, (arr, kw, note) in enumerate(panels):
            ax = ax_grid[r][c]
            ax.imshow(arr, **kw)
            ys, xs = np.nonzero(obs > 0)
            ax.scatter(xs + 0.5, ys + 0.5, s=4, marker="s", facecolor="none",
                       edgecolor="#FF2D2D", linewidths=0.7, alpha=0.9, zorder=5)
            if r == 0:
                ax.set_title(titles[c], fontsize=9)
            if c == 0:
                ax.set_ylabel("%s\n%s %% observed\n(%d cells)"
                              % (city_short(city), f"{rate*100:g}", n_obs),
                              fontsize=8.5)
            if note:
                ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=7.5,
                        color="#111", va="bottom", ha="left", zorder=6,
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.2))
            ax.set_xticks([])
            ax.set_yticks([])
        if r == 0:
            pl_im = ax_grid[r][1].images[-1]
            p_im = ax_grid[r][2].images[-1]

    if pl_im is not None:
        cb = fig.colorbar(pl_im, cax=cax_pl, label="IDW excess loss / dB")
        cb.ax.tick_params(labelsize=7.5)
        cb.ax.yaxis.label.set_size(8)
    if p_im is not None:
        cb = fig.colorbar(p_im, cax=cax_p, label="diffusion probability p")
        cb.ax.tick_params(labelsize=7.5)
        cb.ax.yaxis.label.set_size(8)

    fig.suptitle("Occlusion-map reconstruction from sparse measurements — "
                 "red squares are the observed cells.\n"
                 "Warning: the three rows are *not* at the same sampling rate "
                 "(stored examples) — compare columns within a row, not rows.",
                 fontsize=9.5)
    fig.subplots_adjust(left=0.062, right=0.838, top=0.867, bottom=0.025,
                        wspace=0.08, hspace=0.10)
    if save:
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "maps_qualitative.png"), dpi=170)
    return fig


def fig_multistation(save=True):
    rep = load("multistation_geo_v1.json")
    if rep is None:
        print("no multistation results yet")
        return
    rows = rep["rows"]
    ds_vals = sorted({r.get("drop_serving", 0.0) for r in rows})
    fig, axes = plt.subplots(1, max(1, len(ds_vals)), figsize=(6.2 * max(1, len(ds_vals)), 4.2),
                             squeeze=False)
    for j, pds in enumerate(ds_vals):
        ax = axes[0, j]
        sub = [r for r in rows if r.get("drop_serving", 0.0) == pds]
        for i, k in enumerate(("serving", "all_mean", "fusion")):
            ax.plot([r["dropout"] for r in sub], [r[k]["f1_macro"] for r in sub],
                    "o-", color=CLR[i], label=k)
        for i, k in enumerate(("serving", "all_mean", "fusion")):
            ax.plot([r["dropout"] for r in sub],
                    [r[k]["false_alarm_rate"] for r in sub], "s--", color=CLR[i],
                    alpha=0.45, label=f"{k} FAR")
        ax.set_xlabel("probability a non-serving link is missing")
        ax.set_ylabel("macro F1 / false-alarm rate")
        ax.set_title(f"serving link lost with p = {pds:.0%}")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("3-station cooperative sensing (24 000 scenes, 21 cities)")
    fig.tight_layout()
    if save:
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(os.path.join(FIG, "multistation_dropout.png"), dpi=160)
    return fig


# ---------------------------------------------------------------------------
# slim 版说明：原 make_figures.py 还包含 fig_obstacle / fig_identifiability /
# fig_sampling 三个函数，分别对应"13 通道扩散重建筑足迹""可辨识性上界"
# "自适应采样"实验——这些内容在《阶段报告(2026-12-15)》中没有出现，已随相应
# 脚本与结果一并移除。本文件只生成报告中的 5 张图：
#   图1 classification_ablation.png   图2 classification_per_city.png
#   图3 multistation_dropout.png      图4 maps_sampling_curve.png
#   图5 maps_qualitative.png
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all", choices=["all", "cls", "maps", "ms"])
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    if args.what in ("all", "cls"):
        fig_classification()
        fig_per_city()
    if args.what in ("all", "maps"):
        fig_maps()
        fig_maps_qualitative()
    if args.what in ("all", "ms"):
        fig_multistation()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
