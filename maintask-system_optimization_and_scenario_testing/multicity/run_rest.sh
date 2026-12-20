#!/usr/bin/env bash
# 本机实际使用的补跑队列（slim 版：仅保留阶段报告引用的实验）。
# 在 multicity/ 目录下用带 torch/sklearn 的解释器运行。
#
# 说明：diffusion2d.ddim 的采样器缺陷已修复——“从噪声采样”(start_frac=0) 现在
# 正确地从 t=T-1 出发；本包 results/ 中的扩散数字均为修复后的 *_full.json。
set -u
PY="/c/Users/15284/h381_scratch/venv313/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")"

run() { echo "### $*" ; "$PY" -u "$@" ; }

# --- 任务一：低代价接收机（CSI 全置零，L0-L2；结果进入图1 第三栏）----------
run run_classification.py --protocol geo  --models L0,L1,L2 --zero-csi --epochs 45 --threads 2 --tag L
run run_classification.py --protocol city --models L0,L1,L2 --zero-csi --epochs 45 --threads 2 --tag L

# --- 任务二：多站协同（表5.3 的行：非服务链缺失 0/0.3/0.6，服务链缺失 0/0.4）
run run_multistation.py --epochs 50 --dropouts 0.0,0.3,0.6 --drop-serving 0.0,0.4 --threads 6 --tag v1

# --- 任务三：插值基线（表4.2 的 idw_pl / idw_excess / idw_otsu）------------
run run_maps.py --rates 0.002,0.005,0.01,0.03,0.08 --reps 3 \
    --methods idw_pl,idw_excess,idw_otsu --tag baseline

# --- 分析与图表 -------------------------------------------------------------
run analyze_features.py
run make_figures.py
echo "### ALL DONE"
