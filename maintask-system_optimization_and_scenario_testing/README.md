# 阶段报告二（2026-12-15）相关代码精简包

本目录系**《基于AI的低空无线环境认知与风险预测系统优化与多城市测试——阶段报告》（阮辅强，2026-12-15）**
直接相关的代码及运行所需的数据/模型/结果/图。

| 项目 | 说明 |
|---|---|
| 来源 | `multicity/`（本轮多城市实验，报告主体）+ `code/` 中被直接导入的 5 个 v2.0 模块（只读复用） |
| 覆盖的报告内容 | 任务一 环境状态识别（M0–M4、L0–L2，表5.1/5.2、图1/2）；任务二 多站协同（表5.3、图3）；任务三 遮挡态势图重构（IDW+Otsu/GMM/物理门限、条件扩散、SDEdit、DPS；表5.4/5.5、图4/5）；任务Ex 射线交点证据图（表5.6）；表1/表3 的数据集 |
| 规模 | 约 141 MB（其中 `obstacle_evidence.npz` 110 MB）；26 个 Python 文件 + `run_rest.sh` + 数据/模型/结果/图 |
| 状态 | 已在 Python 3.13 + torch 2.15 (CPU) 环境完成导入自检与四项任务冒烟测试；`make_figures.py` 重画 5 张图与随包图逐字节一致 |

---

## 文档导航

| 文档 | 内容 |
|---|---|
| **[核心程序设计思路.md](核心程序设计思路.md)** | 总体架构、六条设计原则、数据层/任务一/二/三/Ex 每个模块的设计与公式、指标、工程实现、slim 改动、已知局限 |
| **[用户使用手册.md](用户使用手册.md)** | 环境准备、目录说明、开箱验证（含实测命令与耗时）、全量复现命令与参考耗时、报告数字核对指南、数据重建、常见问题、二次开发指引、验收清单 |
| [数据与结果文件说明.md](数据与结果文件说明.md) | 4 个派生数据集的字段/形状、模型文件结构、10 个结果 JSON 的 schema、5 张图与报告图号对应 |
| [代码与实验报告对照.md](代码与实验报告对照.md) | 报告章节/表/图 ↔ 脚本 ↔ 结果文件总表；收录/未收录清单及理由；slim 改动记录；数字核对记录与文档细节注记 |

---

## 目录结构

```
maintask-system_optimization_and_scenario_testing/
├── README.md                        ← 本文件
├── 核心设计思路.md
├── 用户使用手册.md
├── 数据与结果文件说明.md
├── 代码与实验报告对照.md
│
├── code/                            上一版 v2.0 的复用模块（未改动）
│   ├── config.py
│   ├── feature_engineering.py
│   ├── env_classifier.py
│   ├── diffusion_map.py
│   └── radio_physics.py
│
└── multicity/                       本轮多城市 DeepMIMO 实验
    ├── dm_multicity.py              公共库：场景加载、逐链路物理量、CIR、遮挡
    ├── build_dataset.py             → data/multicity_v1.npz（任务一）
    ├── build_maps.py                → data/multicity_maps.npz（任务三）
    ├── build_multistation.py        → data/multistation_v1.npz（任务二）
    ├── build_obstacle_evidence.py   → data/obstacle_evidence.npz（任务Ex）
    ├── features.py                  M0–M4 / L0–L2 特征目录
    ├── run_classification.py        任务一主程序
    ├── analyze_features.py          单特征判别力
    ├── multi_station.py             SiteNet / MeanPoolNet / 训练
    ├── run_multistation.py          任务二主程序
    ├── map_pipeline.py              任务三核心库
    ├── run_maps.py                  IDW 基线驱动器
    ├── diffusion2d.py               物理条件扩散（CondUNet / DDIM / SDEdit / DPS）
    ├── run_maps_diff.py             扩散训练（17 城训练 / 4 城留出）
    ├── eval_maps.py                 扩散与基线同观测评测
    ├── run_obstacle_evidence.py     任务Ex 证据图评分
    ├── run_all.py                   一键编排（data / quick / full / figures）
    ├── run_rest.sh                  补跑命令存档
    ├── make_figures.py              报告图1–图5
    ├── scene_stats.py + scene_stats.json    表1 场景统计
    ├── tools/
    │   ├── probe_interaction.py     任务Ex 前置探针（需 deepmimo）
    │   └── t_sampler.py             采样器条件依赖自检
    ├── data/                        4 个派生数据集 + meta
    ├── models/diff_full.pt          扩散先验权重（341 389 参数）
    ├── results/                     报告引用的 10 个结果文件
    └── figures/                     报告图1–图5（5 张 PNG）
```

---

## 快速开始

```bash
cd <文件存放位置>/multicity
PY="本机含 torch/sklearn 的解释器"   

"$PY" make_figures.py                              # 重画报告图1–图5（与随包图一致）
"$PY" run_all.py --stage quick                     # 1–2 分钟的自检
"$PY" run_all.py --stage full                      # 复现报告全部实验（CPU 数小时）
```

详细步骤、冒烟命令、常见问题见 [用户使用手册.md](用户使用手册.md)。

---

## 备注

- **收录**：`multicity/` 中报告实际引用的 19 个 Python 脚本 + `run_rest.sh` + 2 个工具脚本；`code/` 中被导入的 5 个模块；任务一/二/三/Ex 的数据集、扩散模型、被报告引用的结果 JSON 与 5 张图。
