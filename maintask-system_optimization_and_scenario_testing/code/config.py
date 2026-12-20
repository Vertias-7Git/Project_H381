"""
全局配置：频段、传播模型参数、城市布局、数据集与实验设置。

本原型对应"基于AI的低空无线环境认知与风险预测"优化版：
- 环境状态收缩为三类：正常(normal) / 障碍遮挡(obstacle) / 同频干扰(interference)
- 传播模型按频段选择 3GPP TR 38.901 UMa / UMi（不再使用 Okumura-Hata 覆盖全频段）
- 同频干扰按 SIR 物理注入，显式区分 RSSI / RSRP / SNR / SINR
"""

import math
from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass(frozen=True)
class BandConfig:
    id: int
    key: str
    name_cn: str
    fc_ghz: float
    bw_mhz: float
    eirp_dbm: float          # 基站等效全向辐射功率
    model: str               # 'UMa' (3GPP 城市宏蜂窝) / 'UMi' (3GPP 微蜂窝/毫米波)
    h_bs_m: float            # 基站天线高度
    alpha_db_per_km: float   # 分子吸收/大气衰减（非降雨）
    sigma_los_db: float      # LOS 阴影衰落标准差
    sigma_nlos_db: float     # NLOS 阴影衰落标准差


BANDS: Tuple[BandConfig, ...] = (
    BandConfig(0, "sub_6ghz", "3.5 GHz", 3.5, 100.0, 38.0, "UMa", 25.0, 0.0, 4.0, 6.0),
    BandConfig(1, "mmwave_28", "28 GHz", 28.0, 100.0, 55.0, "UMi", 10.0, 0.2, 4.0, 8.7),
    BandConfig(2, "mmwave_60", "60 GHz", 60.0, 100.0, 55.0, "UMi", 10.0, 15.0, 4.0, 8.7),)
BAND_BY_KEY = {b.key: b for b in BANDS}
BAND_BY_ID = {b.id: b for b in BANDS}

CLASS_NAMES = ("normal", "obstacle", "interference")
CLASS_NAMES_CN = ("正常", "障碍遮挡", "同频干扰")
N_CLASSES = len(CLASS_NAMES)

SPEED_OF_LIGHT = 299_792_458.0
NOISE_FIGURE_DB = 7.0
THERMAL_NOISE_DBM_HZ = -174.0

# 城市/区域
AREA_SIZE_M = 980.0
CITY_PITCH_M = 140.0
CITY_STREET_M = 35.0
CITY_N_BLOCKS = 7
BUILDING_HEIGHT_RANGE = (25.0, 90.0)

# 基站位置（街道交叉口）
BASE_STATIONS = (
    (140.0, 140.0, 25.0),
    (840.0, 140.0, 25.0),
    (140.0, 840.0, 25.0),
    (840.0, 840.0, 25.0),
)
N_STATIONS = len(BASE_STATIONS)

# 同频干扰源（另一运营商基站）候选位置：街道交叉口
INTERFERER_POSITIONS = (
    (280.0, 280.0, 25.0),
    (560.0, 280.0, 25.0),
    (700.0, 420.0, 25.0),
    (420.0, 420.0, 25.0),
    (280.0, 700.0, 25.0),
    (560.0, 700.0, 25.0),
    (420.0, 140.0, 25.0),
    (840.0, 420.0, 25.0),
)

# 无人机飞行高度（低空）
UAV_ALT_RANGE_M = (30.0, 150.0)

# 同频干扰判决门限：SIR <= 该值判为干扰状态（弱干扰作为正常类的难例）
SIR_INTERFERENCE_THRESHOLD_DB = 12.0
SIR_STRONG_RANGE_DB = (-5.0, 12.0)
SIR_WEAK_RANGE_DB = (15.0, 25.0)

# 数据集规模
N_SCENES_PER_CLASS = 3000
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 特征集合（消融：M0 -> M1 -> M2）
ALL_PRIMITIVE_FEATURES = (
    "rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr",
)
PRIMITIVE_FEATURES = (
    "rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr",
)
M0_FEATURES = PRIMITIVE_FEATURES                     # 原型特征（无显式 SINR）
M1_FEATURES = PRIMITIVE_FEATURES + ("sinr",)         # + 显式 SINR
DERIVED_FEATURES = (
    "rssi_rsrp", "sinr_snr", "snr_pl", "rsrp_pl", "log_ds",
)
CSI_MORPH_FEATURES = (
    "csi_papr", "csi_peak", "csi_nz", "csi_ds",
    "csi_first", "csi_flat", "csi_phasecv",
)
M2_FEATURES = M1_FEATURES + DERIVED_FEATURES + CSI_MORPH_FEATURES

# 校准/判决
N_CALIBRATION_BINS = 10
FAR_CONSTRAINT = 0.10
FAR_TIGHT = 0.05
RISK_REJECT_LOW = 0.35
RISK_REJECT_HIGH = 0.65

# 态势地图
MAP_GRID = 64
MAP_UAV_ALT_M = 130.0
MAP_REF_BS = (420.0, 420.0, 25.0)
MAP_INTERFERER = (840.0, 140.0, 25.0)

# 训练
RANDOM_SEED = 2026
ENSEMBLE_SEEDS = (7, 17, 27, 37, 47)


def band_of(key: str) -> BandConfig:
    return BAND_BY_KEY[key]


def noise_floor_dbm(band: BandConfig) -> float:
    return THERMAL_NOISE_DBM_HZ + 10.0 * math.log10(band.bw_mhz * 1e6) + NOISE_FIGURE_DB


def config_dict() -> dict:
    return {
        "bands": [asdict(b) for b in BANDS],
        "base_stations": BASE_STATIONS,
        "interferer_positions": INTERFERER_POSITIONS,
        "area_size_m": AREA_SIZE_M,
        "classes": CLASS_NAMES,
        "uav_alt_range_m": UAV_ALT_RANGE_M,
        "sir_threshold_db": SIR_INTERFERENCE_THRESHOLD_DB,
        "features": {
            "M0": list(M0_FEATURES),
            "M1": list(M1_FEATURES),
            "M2": list(M2_FEATURES),
        },
        "far_constraint": FAR_CONSTRAINT,
        "seed": RANDOM_SEED,
    }
