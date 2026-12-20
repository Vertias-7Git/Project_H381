# 低空无线环境认知：原型优化与攻防实验

本目录是阶段报告二的实验测试床，数据来自 **DeepMIMO v4 `asu_campus_3p5`** 射线追踪场景（3.5 GHz，35 栋建筑），标签收缩为三类：

| 标签 | 构造规则 |
|---|---|
| normal (0) | LOS 链路，无同频干扰 |
| obstacle (1) | NLOS 链路（无直射径） |
| interference (2) | LOS 链路 + 注入同频干扰源，SIR ~ U(−5, 10) dB |

同频干扰类是在信道/测量层按 SIR 物理注入的（DeepMIMO 原生场景没有干扰标签），注入后 RSSI、RSRP、SNR、SINR 与 CSI 自洽。数据构建见 `code/build_dataset.py`，固定种子 2026，9000 样本，按 70/15/15 分层划分。

## 模型

| 模型 | 特征 | 说明 |
|---|---|---|
| M0 | RSSI、路径损耗、时延扩展、多普勒、SNR、RSRP + CSI | 原型特征 |
| M1 | M0 + 显式 SINR | 优化特征，Focal + 温度校准 + FAR 约束阈值 |
| M2 | M1 + 5 个物理派生量 + 7 个 CSI 形态量 | 5 种子集成，最终优化模型 |

派生量：RSSI−RSRP、SINR−SNR、SNR+路径损耗、RSRP+路径损耗、log(1+时延扩展)；CSI 形态量：峰均比、峰值抽头、稀疏度、抽头域时延扩展、首径能量、谱平坦度、相位圆方差（`code/feature_engineering.py`）。

## 主要结果（DeepMIMO 测试集，1350 样本）

| 模型 | 宏 F1 | 风险检出率 | 虚警率 | 正常/遮挡/干扰召回 |
|---|---|---|---|---|
| M0 | 0.929 | 0.914 | 0.029 | 0.971 / 0.889 / 0.924 |
| M1 | 0.966 | 0.970 | 0.040 | 0.960 / 0.940 / 0.998 |
| **M2** | **0.975** | **0.980** | **0.033** | 0.967 / 0.960 / 0.998 |

## 攻防实验

- E1 干净性能对比（M0/M1/M2）
- E2 白盒 PGD 逃逸（M1 独立特征扰动；M2 物理一致攻击：只改可上报原语，派生特征自动重算）
- E3 PGD 对抗训练防御
- E4 物理一致性校验（SNR+PL、RSRP+PL、RSSI−RSRP、SINR≤SNR）
- E5 后门投毒（风险样本 10%，占训练集 6.7%）+ 激活聚类清洗
- E6 反序列化与供应链：恶意 pickle、对象数组 npz、torch checkpoint、HMAC 完整性
- E7 NaN/Inf 失效开放（fail-open）与 fail-closed 输入校验

关键结论：M2 干净指标全面优于原型，但物理一致逃逸在 ε=5 dB 下漏检率由 M1 的 0.089 升至 0.320；物理一致性校验将其降至 0.036（干净样本隔离率 0.7%）。因此优化与防御必须联合复评。

## 复现

```bash
cd code
python build_dataset.py                 # 需要 DeepMIMO 场景：I:\deepmimo\deepmimo_scenarios_3p5
python run_baselines.py                 # 训练/评估 M0、M1 -> models/M0.pt, M1.pt
python train_m2.py                      # 训练 M2 集成 -> models/M2.pt, results/m2_metrics.json
python run_experiments.py               # E1–E7（约 6–7 分钟 CPU）
python attack_m2.py                     # M2 物理一致逃逸
python compare_evasion.py               # M1/M2 同预算对照 + 物理校验
python artifact_extra.py                # npz / torch 供应链测试
python plots.py                         # 生成 results/figs/*
```

汇总结果：`results/experiment_summary.json`；报告生成：`../docs/make_report.py`（依赖 `python-docx` 与 Word COM 导出 PDF）。

## 局限

- 干扰类为物理注入而非真实同频源，SIR 分布与实测存在差距；
- 仅使用单一 DeepMIMO 场景，跨场景与真实采集数据尚未验证；
- 攻击为白盒，黑盒迁移与物理层攻击未覆盖；
- 激活聚类清洗需要已知类别嵌入，在线成本较高。
