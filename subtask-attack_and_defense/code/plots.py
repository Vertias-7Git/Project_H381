"""Generate report figures from the attack-defence experiment results."""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 170
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#c2c2c2"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#e7e7e7"
plt.rcParams["grid.linewidth"] = 0.6
plt.rcParams["text.color"] = "#191919"
plt.rcParams["axes.labelcolor"] = "#191919"
plt.rcParams["xtick.color"] = "#666666"
plt.rcParams["ytick.color"] = "#666666"
plt.rcParams["legend.frameon"] = False

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK2 = "#666666"
OUT = "../results/figs"


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig_dataset():
    d = np.load("../data/deepmimo_3class.npz")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    names = ["正常", "障碍遮挡", "同频干扰"]
    cols = [C1, C2, C3]
    rng = np.random.default_rng(0)
    for ax, (fx, fy, xl, yl), title in zip(
            axes,
            [("rssi", "sinr", "RSSI / dBm", "SINR / dB"),
             ("path_loss", "delay_spread", "路径损耗 / dB", "均方根时延扩展 / ns")],
            ["(a) 测量域可分性", "(b) 信道域可分性"]):
        for c in range(3):
            idx = np.where(d["label"] == c)[0]
            idx = rng.choice(idx, size=min(1800, len(idx)), replace=False)
            ax.scatter(d[fx][idx], d[fy][idx], s=7, alpha=0.42,
                       color=cols[c], linewidths=0, label=names[c])
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.set_title(title, fontsize=13, loc="left")
        ax.grid(True, alpha=0.7)
    axes[0].legend(loc="upper right", fontsize=10.5, markerscale=2.2)
    axes[0].set_ylim(-25, 65)
    save(fig, "fig_dataset.png")


def fig_performance():
    r = json.load(open("../results/attack_defense_results.json", encoding="utf-8"))
    m2r = json.load(open("../results/m2_metrics.json", encoding="utf-8"))
    m0, m1 = r["clean"]["M0"], r["clean"]["M1"]
    m2 = m2r["test"]
    metrics = [("f1_macro", "F1（宏平均）"), ("detection_rate", "风险检出率"),
               ("false_alarm_rate", "虚警率")]
    x = np.arange(len(metrics)); w = 0.25
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    vals = [[m0[k] for k, _ in metrics], [m1[k] for k, _ in metrics],
            [m2[k] for k, _ in metrics]]
    labels = ["原型特征 M0", "优化特征 M1", "M2（派生特征+集成）"]
    cols = [C1, C2, C3]
    for i, (v, lab, col) in enumerate(zip(vals, labels, cols)):
        bars = ax.bar(x + (i - 1) * w, v, w, color=col, label=lab, zorder=3)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f"{b.get_height():.3f}", ha="center", va="bottom",
                    fontsize=9.5, color="#191919")
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in metrics])
    ax.set_ylim(0, 1.10); ax.set_ylabel("指标值")
    ax.grid(True, axis="y", alpha=0.7, zorder=0)
    ax.legend(loc="upper right", ncol=3, fontsize=9.5)
    ax.set_title("DeepMIMO 测试集上的三分类性能", fontsize=13, loc="left")
    save(fig, "fig_performance.png")


def fig_confusion():
    r = json.load(open("../results/attack_defense_results.json", encoding="utf-8"))
    m2r = json.load(open("../results/m2_metrics.json", encoding="utf-8"))
    names = ["正常", "遮挡", "干扰"]
    data = {"M0": (r["clean"]["M0"]["confusion_matrix"], r["clean"]["M0"]["f1_macro"]),
            "M1": (r["clean"]["M1"]["confusion_matrix"], r["clean"]["M1"]["f1_macro"]),
            "M2": (m2r["test"]["confusion_matrix"], m2r["test"]["f1_macro"])}
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7))
    for ax, tag in zip(axes, ["M0", "M1", "M2"]):
        cm = np.array(data[tag][0], dtype=float)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        fontsize=9.5, color="white" if cm[i, j] > 0.62 * cm.max() else "#191919")
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(names); ax.set_yticklabels(names)
        ax.set_xlabel("预测", labelpad=4); ax.set_ylabel("真实", labelpad=10)
        ax.set_title(f"{tag}（F1={data[tag][1]:.3f}）", fontsize=12, loc="left")
        ax.spines[:].set_visible(False)
    save(fig, "fig_confusion.png")


def fig_evasion():
    r = json.load(open("../results/attack_defense_results.json", encoding="utf-8"))
    cmp = json.load(open("../results/evasion_compare.json", encoding="utf-8"))
    ev = r["evasion"]; at = r["adversarial_training"]["evasion"]
    ph = r["physics_defence"]["evasion"]
    bx = sorted(int(k) for k in ev)
    y_ev = [ev[str(b)]["missed_detection_asr"] for b in bx]
    b_at = sorted(int(k) for k in at)
    y_at = [at[str(b)]["missed_detection_asr"] for b in b_at]
    b_ph = sorted(int(k) for k in ph)
    y_ph = [ph[str(b)]["asr_with_check"] for b in b_ph]
    b_m2 = sorted(int(k) for k in cmp["M2"])
    y_m2 = [cmp["M2"][str(b)]["asr_no_check"] for b in b_m2]
    y_m2c = [cmp["M2"][str(b)]["asr_with_check"] for b in b_m2]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(bx, y_ev, "-o", color=C1, lw=2, ms=5.5, label="M1 无防御")
    ax.plot(b_m2, y_m2, "--D", color="#8e44ad", lw=2, ms=5, label="M2 物理一致攻击")
    ax.plot(b_at, y_at, "-s", color=C2, lw=2, ms=5.5, label="M1 + 对抗训练")
    ax.plot(b_ph, y_ph, "-^", color=C3, lw=2, ms=5.5, label="M1 + 物理一致性校验")
    ax.plot(b_m2, y_m2c, ":v", color="#0f8a6b", lw=2, ms=5.5, label="M2 + 物理一致性校验")
    ax.set_xlabel("特征伪造预算 ε / dB")
    ax.set_ylabel("漏检攻击成功率 ASR")
    ax.set_ylim(0, 0.82); ax.set_xlim(0, 32)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper left", fontsize=9.5, ncol=2)
    ax.set_title("逃逸攻击：把风险状态伪装为正常", fontsize=13, loc="left")
    save(fig, "fig_evasion.png")


def fig_backdoor():
    r = json.load(open("../results/attack_defense_results.json", encoding="utf-8"))
    bd = r["backdoor"]; d = bd["activation_clustering_defence"]
    labels = ["后门模型\n(投毒 6.7%)", "仅触发语义\n(干净模型)", "聚类清洗后\n重新训练"]
    vals = [bd["backdoor_asr"], bd["trigger_only_asr_clean_model"], d["backdoor_asr"]]
    cols = [C2, INK2, C3]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    bars = ax.bar(labels, vals, color=cols, width=0.55, zorder=3)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                f"{b.get_height():.3f}", ha="center", fontsize=11.5)
    ax.set_ylim(0, 0.72); ax.set_ylabel("触发样本漏检率 ASR")
    ax.grid(True, axis="y", alpha=0.7, zorder=0)
    ax.set_title("(a) 后门攻击与清洗效果", fontsize=12, loc="left")
    ax = axes[1]
    mets = [("f1_macro", "F1"), ("detection_rate", "检出率"), ("false_alarm_rate", "虚警率")]
    x = np.arange(len(mets)); w = 0.34
    v1 = [bd["clean"][k] for k, _ in mets]; v2 = [d["clean"][k] for k, _ in mets]
    ax.bar(x - w / 2, v1, w, color=C1, label="投毒模型", zorder=3)
    ax.bar(x + w / 2, v2, w, color=C3, label="清洗后", zorder=3)
    for i in range(len(mets)):
        ax.text(i - w / 2, v1[i] + 0.012, f"{v1[i]:.3f}", ha="center", fontsize=9.5)
        ax.text(i + w / 2, v2[i] + 0.012, f"{v2[i]:.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in mets])
    ax.set_ylim(0, 1.3); ax.grid(True, axis="y", alpha=0.7, zorder=0)
    ax.legend(fontsize=10, loc="upper right", ncol=2)
    ax.set_title("(b) 清洗对正常性能的影响", fontsize=12, loc="left")
    save(fig, "fig_backdoor.png")


def fig_pipeline():
    """Attack-surface diagram of the prototype pipeline."""
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    stages = [
        ("多站/多频\n测量采集", 0.3), ("CSI/RSSI/RSRP\n特征上报", 2.1),
        ("数据集与\n模型仓库", 3.9), ("环境状态\n分类推理", 5.7),
        ("态势地图与\n风险告警", 7.5),
    ]
    for text, x in stages:
        box = FancyBboxPatch((x, 2.0), 1.55, 1.0, boxstyle="round,pad=0.04,rounding_size=0.08",
                             fc="#f2f7fd", ec=C1, lw=1.2)
        ax.add_patch(box)
        ax.text(x + 0.775, 2.5, text, ha="center", va="center", fontsize=11.5)
    for x in [1.9, 3.7, 5.5, 7.3]:
        ax.add_patch(FancyArrowPatch((x, 2.5), (x + 0.18, 2.5), arrowstyle="-|>",
                                     mutation_scale=11, color=INK2, lw=1.1))
    threats = [
        ("A1 传感器/链路欺骗\n（逃逸、失效开放）", 0.30, 3.55, C2),
        ("A2 投毒数据\n（后门）", 3.70, 3.55, C2),
        ("A3 不可信模型文件\n（反序列化 RCE）", 5.55, 3.55, C2),
        ("A4 虚警/漏检\n（业务层）", 7.40, 3.55, C2),
    ]
    for text, x, y, col in threats:
        ax.add_patch(FancyBboxPatch((x, y), 1.72, 0.72, boxstyle="round,pad=0.03,rounding_size=0.06",
                                    fc="#fdf1e9", ec=col, lw=1.0))
        ax.text(x + 0.86, y + 0.36, text, ha="center", va="center", fontsize=10.5)
    defenses = [
        "D1 物理一致性+对抗训练", "D2 激活聚类+可信子集",
        "D3 白名单加载+HMAC", "D4 阈值校准+多站验证",
    ]
    for text, x in zip(defenses, [0.30, 2.60, 4.90, 7.20]):
        ax.text(x, 1.25, text, fontsize=10, color="#0a6b2d")
    ax.text(0.30, 0.60, "防御：输入校验 · 数据清洗 · 供应链完整性 · 判决校准与冗余",
            fontsize=10.5, color="#191919")
    ax.set_title("原型系统的攻击面与对应防御", fontsize=13, loc="left")
    save(fig, "fig_pipeline.png")


if __name__ == "__main__":
    fig_dataset()
    fig_performance()
    fig_confusion()
    fig_evasion()
    fig_backdoor()
    fig_pipeline()
