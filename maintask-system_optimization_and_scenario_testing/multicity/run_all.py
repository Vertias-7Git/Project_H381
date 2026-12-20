"""One-command reproduction of the multi-city DeepMIMO experiment round (slim).

    python run_all.py --stage data      # build the datasets (needs DeepMIMO scenarios)
    python run_all.py --stage quick     # fast sanity run of every experiment
    python run_all.py --stage full      # full runs (hours on CPU)
    python run_all.py --stage figures   # re-draw the 5 figures used in the report

slim 版与原 multicity/run_all.py 的差别：只保留《阶段报告(2026-12-15)》实际
引用的实验，去掉了域适配、自适应采样、建筑足迹(13 通道扩散/可辨识性/幻觉检测)
等本报告未涉及的部分，详见 ../核心程序设计思路.md 与 ../代码与实验报告对照.md。

Datasets are cached under data/; results land in results/, figures in figures/.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

# 本机把训练栈(torch/sklearn)与 DeepMIMO 装在两棵 site-packages 里；若不存在则
# 忽略。换机器时请删掉这两行，改用你自己的解释器/虚拟环境。
CANDIDATE_SITE_PACKAGES = [
    r"C:\Users\15284\h381_scratch\venv313\Lib\site-packages",
    r"C:\Users\15284\AppData\Local\Programs\Python\Python313\Lib\site-packages",
]


def env():
    e = dict(os.environ)
    parts = [p for p in CANDIDATE_SITE_PACKAGES if os.path.isdir(p)]
    if parts:
        e["PYTHONPATH"] = os.pathsep.join(parts) + os.pathsep + e.get("PYTHONPATH", "")
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def run(cmd, log=None):
    print("\n$", " ".join(cmd), flush=True)
    if log:
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        with open(os.path.join(HERE, "logs", log), "w", encoding="utf-8") as f:
            subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                           check=False, env=env())
    else:
        subprocess.run(cmd, cwd=HERE, check=False, env=env())


STAGES = {
    # 表1/表3 的数据集。需要挂载 DeepMIMO 场景库（默认 I:\deepmimo\deepmimo_scenarios_3p5）
    "data": [
        ["build_dataset.py", "--per-class", "600"],
        ["build_maps.py", "--grid", "128"],
        ["build_multistation.py", "--per-class", "400"],
        ["build_obstacle_evidence.py"],
    ],
    "quick": [
        ["run_classification.py", "--protocol", "geo", "--models", "M0,M4",
         "--epochs", "4", "--tag", "quick"],
        ["run_maps.py", "--rates", "0.01,0.05", "--reps", "1", "--tag", "quick"],
        ["run_multistation.py", "--epochs", "3", "--tag", "quick"],
    ],
    "full": [
        # --- 任务一：环境状态识别（表5.1 / 表5.2 / 图1 / 图2）------------------
        ["run_classification.py", "--protocol", "geo", "--models", "M0,M1,M2,M3,M4",
         "--epochs", "45", "--threads", "4", "--tag", "v1"],
        ["run_classification.py", "--protocol", "city", "--models", "M0,M1,M2,M3,M4",
         "--epochs", "45", "--threads", "4", "--tag", "v1"],
        # 低代价接收机 L0-L2（CSI 全置零），结果进入图1 的第三栏
        ["run_classification.py", "--protocol", "geo", "--models", "L0,L1,L2",
         "--zero-csi", "--epochs", "45", "--threads", "2", "--tag", "L"],
        ["run_classification.py", "--protocol", "city", "--models", "L0,L1,L2",
         "--zero-csi", "--epochs", "45", "--threads", "2", "--tag", "L"],
        ["analyze_features.py"],
        # --- 任务二：多站协同感知（表5.3 / 图3）------------------------------
        ["run_multistation.py", "--epochs", "50",
         "--dropouts", "0.0,0.3,0.6", "--drop-serving", "0.0,0.4",
         "--threads", "6", "--tag", "v1"],
        # --- 任务三：遮挡态势图重构（表5.4 / 表5.5 / 图4 / 图5）----------------
        ["run_maps.py", "--rates", "0.002,0.005,0.01,0.03,0.08", "--reps", "3",
         "--tag", "baseline"],
        ["run_maps_diff.py", "--variant", "full", "--rates", "0.002,0.01,0.05",
         "--reps", "4", "--test-reps", "2", "--epochs", "200", "--lr", "1e-3",
         "--crop", "64", "--threads", "6", "--tag", "full"],
        ["eval_maps.py", "--model", "models/diff_full.pt", "--variant", "full",
         "--rates", "0.002,0.01,0.05", "--reps", "2", "--n-samples", "2",
         "--guidance", "0.0,0.3", "--sdedit", "0.05,0.15", "--steps", "30",
         "--threads", "5", "--save-examples", "3", "--tag", "full"],
        # --- 任务Ex：射线交点证据图（表5.6）----------------------------------
        ["run_obstacle_evidence.py"],
    ],
    "figures": [["make_figures.py"]],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="quick", choices=list(STAGES))
    ap.add_argument("--python", default=PY)
    args = ap.parse_args()
    for cmd in STAGES[args.stage]:
        run([args.python, "-u"] + cmd, log=cmd[0].replace(".py", "") + ".log")


if __name__ == "__main__":
    main()
