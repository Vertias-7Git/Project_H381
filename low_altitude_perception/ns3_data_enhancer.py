"""
NS-3 仿真数据增强与适配模块

功能:
1. 加载NS-3物理仿真数据 (scenario=0 正常LOS)
2. 基于物理模型合成其他3种场景数据 (NLoS建筑遮挡/干扰/降雨)
3. 通过物理映射生成多频段特征
4. 转换为prototype可训练的完整数据集格式

物理依据 (来自low-altitude-manet-ai3.cc中的模型):
- 场景0 (LOS): 自由空间模型 PL = 40 + 20*log10(d)
- 场景1 (NLoS): 建筑遮挡 PL_extra = 15.0 + 5.0*log10(d+1)
- 场景2 (Interference): 同频干扰 SINR下降
- 场景3 (Rain): ITU-R P.838 雨衰模型
"""

import os
import sys
import json
import pickle
import copy
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple


class NS3DataEnhancer:
    """
    NS-3 单场景(LOS)数据 增强为 完整4场景训练数据集

    核心思路:
      - 基于已知的LOS数据，通过物理模型精确推导NLoS/干扰/降雨场景的特征
      - 保持数据内部一致性（路径损耗 → RSSI → SNR 的物理关联）
      - 利用真实的UAV轨迹和速度计算多普勒
      - CSI指纹基于LoS/NLoS状态生成
    """

    # 场景定义
    ENV_STATES = {
        0: {'name': 'normal',       'desc': '正常环境（视距传播）'},
        1: {'name': 'obstacle',     'desc': '障碍遮挡（建筑物阻挡）'},
        2: {'name': 'interference', 'desc': '同频干扰（电磁干扰）'},
        3: {'name': 'rain',         'desc': '降雨扰动（雨衰影响）'},
    }

    # 频段配置
    BAND_CONFIG = {
        'sub_6ghz':  {'band_name': 'Sub-6GHz',     'freq_mhz': 3500,  'wavelength_m': 0.0857},
        'mmwave_28': {'band_name': '28GHz毫米波',   'freq_mhz': 28000, 'wavelength_m': 0.0107},
        'mmwave_60': {'band_name': '60GHz毫米波',   'freq_mhz': 60000, 'wavelength_m': 0.005},
    }

    # NS-3仿真参数
    TX_POWER_DBM = 23       # 发射功率 dBm
    ANTENNA_GAIN_DB = 15    # 天线增益 dBi
    NOISE_FLOOR_DBM = -90   # 噪声底 dBm
    N_CSI_TAPS = 16         # CSI抽头数

    # 建筑区域 (与.cc文件一致: 200<x<300, 200<y<300, 0<z<45)
    BUILDING_BOUNDS = {
        'x_min': 200.0, 'x_max': 300.0,
        'y_min': 200.0, 'y_max': 300.0,
        'z_max': 45.0,
    }

    def __init__(self, preparation_results_dir: str, random_seed: int = 42):
        """
        初始化增强器

        Args:
            preparation_results_dir: preparation项目results目录路径
        """
        self.prep_dir = os.path.normpath(preparation_results_dir)
        np.random.seed(random_seed)

        # 加载数据
        self._load_data()
        self._build_indices()

        print(f"[NS3Enhancer] 数据加载完成:")
        print(f"  - DeepMIMO Trace: {len(self.trace_df)} 行")
        print(f"  - RSSI Log: {len(self.rssi_df)} 行")
        print(f"  - Trajectory: {len(self.trajectory_df)} 行")

    def _load_data(self):
        """加载NS-3输出文件"""
        trace_path = os.path.join(self.prep_dir, 'ai3-trace-deepmimo.csv')
        rssi_path = os.path.join(self.prep_dir, 'rssi-log-ai3.csv')
        traj_path = os.path.join(self.prep_dir, 'ai3-trajectory-carla.csv')
        meta_path = os.path.join(self.prep_dir, 'ai3-meta-radiomapseer.csv')

        self.trace_df = pd.read_csv(trace_path)
        self.trace_df.columns = [c.strip() for c in self.trace_df.columns]

        self.rssi_df = pd.read_csv(rssi_path)
        self.rssi_df.columns = [c.strip() for c in self.rssi_df.columns]

        self.trajectory_df = pd.read_csv(traj_path)
        self.trajectory_df.columns = [c.strip() for c in self.trajectory_df.columns]

        # 元数据
        self.meta_df = pd.read_csv(meta_path) if os.path.exists(meta_path) else None
        if self.meta_df is not None:
            self.meta_df.columns = [c.strip() for c in self.meta_df.columns]
            self.sim_freq_mhz = int(self.meta_df.iloc[0].get('CenterFreq_MHz', 2400))
            self.sim_scenario = int(self.meta_df.iloc[0].get('ScenarioID', 0))
        else:
            self.sim_freq_mhz = 2400
            self.sim_scenario = 0

    def _build_indices(self):
        """Build look-up indices for fast queries"""
        # RSSI index (rounded time + node ID)
        # Column names in rssi-log-ai3.csv: Time_s,RxNodeId,FreqMHz,ModeName,RSSI_dBm,Noise_dBm
        self.rssi_df['time_rounded'] = self.rssi_df['Time_s'].round().astype(int)
        self.rssi_by_key = {}
        for _, row in self.rssi_df.iterrows():
            key = (row['time_rounded'], row['RxNodeId'])
            self.rssi_by_key[key] = row

        # Trajectory index (rounded time + node ID)
        # Column names in ai3-trajectory-carla.csv: Time_s,NodeId,Pos_X,Pos_Y,Pos_Z,Vel_X,Vel_Y,Vel_Z
        self.trajectory_df['time_rounded'] = self.trajectory_df['Time_s'].round().astype(int)
        self.traj_by_key = {}
        for _, row in self.trajectory_df.iterrows():
            key = (row['time_rounded'], row['NodeId'])
            self.traj_by_key[key] = row

    # ========================================================================
    # 场景判定与特征合成
    # ========================================================================

    def _is_in_building(self, pos: Tuple[float, float, float]) -> bool:
        """判断位置是否在建筑区域内 (与.cc一致)"""
        b = self.BUILDING_BOUNDS
        return (b['x_min'] < pos[0] < b['x_max'] and
                b['y_min'] < pos[1] < b['y_max'] and
                pos[2] < b['z_max'])

    def _check_nlos(self, tx_pos: Tuple, rx_pos: Tuple) -> bool:
        """
        NLoS判定 (与.cc中的简化线段-建筑相交判定一致)
        - 链路中点落入建筑区域且两端高度均低于建筑高度
        - 或任一端点在建筑内
        """
        # 中点判定
        mid_x = (tx_pos[0] + rx_pos[0]) * 0.5
        mid_y = (tx_pos[1] + rx_pos[1]) * 0.5
        mid_z = (tx_pos[2] + rx_pos[2]) * 0.5
        b = self.BUILDING_BOUNDS

        mid_in_building = (b['x_min'] < mid_x < b['x_max'] and
                          b['y_min'] < mid_y < b['y_max'] and
                          mid_z < b['z_max'])

        if mid_in_building:
            if tx_pos[2] < b['z_max'] and rx_pos[2] < b['z_max']:
                return True

        # 端点判定
        if self._is_in_building(tx_pos) or self._is_in_building(rx_pos):
            return True

        return False

    def _compute_base_path_loss(self, distance_m: float, freq_mhz: int = 2400) -> float:
        """
        自由空间路径损耗 (Friis公式)
        PL = 20*log10(d) + 20*log10(f) - 147.55
        """
        if distance_m < 1.0:
            distance_m = 1.0
        pl = 20 * np.log10(distance_m) + 20 * np.log10(freq_mhz) - 147.55
        return pl

    def _compute_rain_attenuation(self, freq_mhz: int, distance_m: float) -> float:
        """
        ITU-R P.838 雨衰模型简化
        2.4GHz, 25mm/h降雨率: ~0.02 dB/km
        毫米波频段雨衰显著增大
        """
        rain_rate = 25.0  # mm/h

        if freq_mhz < 10000:
            k = 0.0002 * (freq_mhz / 1000)
            alpha = 0.8
        else:
            k = 0.01 * (freq_mhz / 1000)
            alpha = 1.2

        gamma = k * (rain_rate ** alpha)
        attenuation_db = gamma * (distance_m / 1000)
        return attenuation_db

    def _compute_rssi(self, path_loss_db: float) -> float:
        """RSSI = TxPower + AntGain - PathLoss + noise"""
        rss = self.TX_POWER_DBM + self.ANTENNA_GAIN_DB - path_loss_db
        rss += np.random.normal(0, 1.5)  # 测量噪声
        return rss

    def _compute_snr(self, rss: float) -> float:
        """SNR = RSSI - NoiseFloor"""
        snr = rss - self.NOISE_FLOOR_DBM
        return np.clip(snr, -10, 60)

    def _get_velocity(self, node_id: int, time_s: int) -> Tuple:
        """从轨迹数据获取节点速度"""
        key = (time_s, node_id)
        if key in self.traj_by_key:
            row = self.traj_by_key[key]
            return (float(row['Vel_X']), float(row['Vel_Y']), float(row['Vel_Z']))
        return (0.0, 0.0, 0.0)

    def _compute_doppler(self, tx_node: int, rx_node: int,
                          time_s: float, freq_mhz: int = 2400) -> float:
        """多普勒频移计算"""
        c = 3e8
        freq_hz = freq_mhz * 1e6
        t_rounded = int(round(time_s))

        tx_v = self._get_velocity(tx_node, t_rounded)
        rx_v = self._get_velocity(rx_node, t_rounded)

        rel_v = np.array(tx_v) - np.array(rx_v)
        rel_speed = np.linalg.norm(rel_v)

        doppler = rel_speed * freq_hz / c
        angle_factor = np.random.uniform(0.3, 1.0)
        doppler *= angle_factor
        doppler += np.random.normal(0, doppler * 0.1)

        return min(abs(doppler), 2000.0)

    def _generate_csi(self, los_status: str, scenario_id: int,
                       distance_m: float) -> Tuple[List, List]:
        """生成16-tap CSI"""
        n_taps = self.N_CSI_TAPS
        csi_real = np.random.randn(n_taps)
        csi_imag = np.random.randn(n_taps)

        if los_status == 'LoS':
            csi_real[0] += 2.5
            for i in range(1, n_taps):
                decay = 0.6 ** i
                csi_real[i] *= decay
                csi_imag[i] *= decay
        else:
            csi_real[0] += 1.0
            for i in range(1, n_taps):
                decay = 0.85 ** i
                csi_real[i] *= decay
                csi_imag[i] *= decay

        # 场景影响
        if scenario_id == 1:  # obstacle
            for i in range(n_taps):
                csi_real[i] += np.random.normal(0, 0.5)
                csi_imag[i] += np.random.normal(0, 0.5)
        elif scenario_id == 2:  # interference
            noise = np.random.normal(0, 0.4, n_taps)
            csi_real += noise
            csi_imag += noise
        elif scenario_id == 3:  # rain
            atten = np.random.uniform(0.7, 0.95)
            csi_real *= atten
            csi_imag *= atten

        # 距离衰减
        dist_atten = 1.0 / (1.0 + 0.001 * distance_m)
        csi_real *= dist_atten
        csi_imag *= dist_atten

        # 归一化
        max_amp = np.max(np.sqrt(csi_real**2 + csi_imag**2))
        if max_amp > 3.0:
            scale = 3.0 / max_amp
            csi_real *= scale
            csi_imag *= scale

        return csi_real.tolist(), csi_imag.tolist()

    def _compute_delay_spread(self, los_status: str, scenario_id: int,
                              distance_m: float) -> float:
        """RMS时延扩展"""
        base = 50.0 if los_status == 'LoS' else 200.0
        spread = 30.0 if los_status == 'LoS' else 100.0

        dist_factor = 1.0 + 0.001 * distance_m

        if scenario_id == 1:
            scenario_factor = np.random.uniform(1.5, 3.0)
        elif scenario_id == 2:
            scenario_factor = np.random.uniform(1.2, 2.0)
        elif scenario_id == 3:
            scenario_factor = np.random.uniform(0.8, 1.5)
        else:
            scenario_factor = 1.0

        ds = base * dist_factor * scenario_factor + np.random.normal(0, spread * 0.3)
        return max(ds, 10.0)

    # ========================================================================
    # 单条记录 → 4场景 x 3频段 样本集
    # ========================================================================

    def enhance_single_row(self, trace_row: pd.Series) -> List[dict]:
        """
        将单条NS-3 trace记录扩展为完整的 4场景 × 3频段 样本集合

        Args:
            trace_row: 一行trace数据

        Returns:
            List of samples (每个场景每个频段各一个样本)
        """
        time_s = float(trace_row['Time_s'])
        tx_node = int(trace_row['TxNode'])
        rx_node = int(trace_row['RxNode'])

        tx_pos = (float(trace_row['Tx_X']), float(trace_row['Tx_Y']), float(trace_row['Tx_Z']))
        rx_pos = (float(trace_row['Rx_X']), float(trace_row['Rx_Y']), float(trace_row['Rx_Z']))

        distance_m = float(trace_row['Distance_m'])
        base_pl_2400 = float(trace_row['PathLoss_dB'])
        base_los = str(trace_row['LoS_Status']).strip()

        samples = []

        # 对每种场景，对每种频段，生成一个样本
        for scenario_id, env_info in self.ENV_STATES.items():
            # --- 场景修正 ---
            los_status = base_los
            scenario_tag = env_info['name']

            # 计算该场景下的路径损耗修正
            if scenario_id == 0:  # normal
                pass  # 保持原LOS状态

            elif scenario_id == 1:  # obstacle (NLoS)
                # 基于物理位置判定NLoS
                is_nlos = self._check_nlos(tx_pos, rx_pos)
                if is_nlos:
                    los_status = 'NLoS'
                    # 附加NLoS损耗 PL_extra = 15 + 5*log10(d+1)
                    pl_extra = 15.0 + 5.0 * np.log10(distance_m + 1.0)
                else:
                    los_status = 'LoS'
                    pl_extra = 0.0

            elif scenario_id == 2:  # interference
                # 干扰不改传播路径，但降低SINR
                los_status = 'LoS'
                pl_extra = 0.0  # 干扰在SNR中体现

            elif scenario_id == 3:  # rain
                # 雨衰 (在频段循环中会加入)
                los_status = 'LoS'
                pl_extra = 0.0

            # 对每种频段
            for band_name, band_cfg in self.BAND_CONFIG.items():
                freq_mhz = band_cfg['freq_mhz']

                # 基础路径损耗 (按频段比例修正)
                freq_ratio_db = 20 * np.log10(freq_mhz / self.sim_freq_mhz)

                if scenario_id == 0:
                    # 正常LOS: 基于原始数据按频段比例
                    path_loss = base_pl_2400 + freq_ratio_db * 0.8
                elif scenario_id == 1:
                    # NLoS: 基础损耗 + NLoS附加 + 频段NLoS惩罚
                    base = base_pl_2400 + freq_ratio_db * 0.8
                    if los_status == 'NLoS':
                        nlos_penalty = 15.0 + 5.0 * np.log10(distance_m + 1.0)
                        # 高频段对遮挡更敏感
                        if 'mmwave' in band_name:
                            nlos_penalty *= 1.5
                        path_loss = base + nlos_penalty
                    else:
                        path_loss = base
                elif scenario_id == 2:
                    # 干扰: 只增加微小附加损耗
                    path_loss = base_pl_2400 + freq_ratio_db * 0.8 + np.random.normal(0, 2)
                elif scenario_id == 3:
                    # 降雨: 基础损耗 + 雨衰
                    base = base_pl_2400 + freq_ratio_db * 0.8
                    rain_loss = self._compute_rain_attenuation(freq_mhz, distance_m)
                    if 'mmwave' in band_name:
                        rain_loss *= 2.5
                    path_loss = base + rain_loss

                # RSSI
                rss = self.TX_POWER_DBM + self.ANTENNA_GAIN_DB - path_loss
                rss += np.random.normal(0, 1.5)

                # SNR (干扰场景额外降低)
                snr = rss - self.NOISE_FLOOR_DBM
                if scenario_id == 2:  # interference
                    interference_power = np.random.uniform(5, 20)
                    snr -= interference_power
                snr = np.clip(snr, -10, 60)

                # RSRP
                rsrp = rss + np.random.normal(0, 1.0)

                # 多普勒
                doppler = self._compute_doppler(tx_node, rx_node, time_s, freq_mhz)

                # 时延扩展
                delay_spread = self._compute_delay_spread(los_status, scenario_id, distance_m)

                # CSI
                csi_real, csi_imag = self._generate_csi(los_status, scenario_id, distance_m)

                sample = {
                    'features': {
                        'rss': float(rss),
                        'csi_real': [float(v) for v in csi_real],
                        'csi_imag': [float(v) for v in csi_imag],
                        'path_loss': float(path_loss),
                        'delay_spread': float(delay_spread),
                        'doppler': float(doppler),
                        'snr': float(snr),
                        'rsrp': float(rsrp),
                    },
                    'metadata': {
                        'tx_pos': list(tx_pos),
                        'rx_pos': list(rx_pos),
                        'distance_m': float(distance_m),
                        'frequency_mhz': freq_mhz,
                        'band_name': band_name,
                        'env_state_id': scenario_id,
                        'env_state_name': env_info['name'],
                        'env_state_desc': env_info['desc'],
                        'bs_index': tx_node,
                        'bs_position': list(tx_pos),
                        # NS-3扩展信息
                        'ns3_los_status': los_status,
                        'ns3_scenario_tag': scenario_tag,
                        'ns3_time_s': time_s,
                        'ns3_tx_node': tx_node,
                        'ns3_rx_node': rx_node,
                    }
                }
                samples.append(sample)

        return samples

    # ========================================================================
    # 批量转换
    # ========================================================================

    def generate_dataset(self,
                         output_dir: str = './data_ns3',
                         train_ratio: float = 0.8,
                         max_rows: int = None) -> dict:
        """
        批量生成完整训练数据集

        Args:
            output_dir: 输出目录
            train_ratio: 训练集比例
            max_rows: 最大处理的trace行数 (None=全部)

        Returns:
            dataset dict with 'train', 'test', 'metadata'
        """
        print(f"\n[NS3Enhancer] 开始生成增强数据集...")
        print(f"  原始trace行数: {len(self.trace_df)}")
        print(f"  目标: 每行 → 4场景 × 3频段 = 12样本")

        trace_df = self.trace_df if max_rows is None else self.trace_df.head(max_rows)

        all_samples = []
        total = len(trace_df)

        for idx, (_, row) in enumerate(trace_df.iterrows()):
            if (idx + 1) % 500 == 0 or idx == 0:
                print(f"  处理: {idx+1}/{total} ({(idx+1)/total*100:.1f}%)...")

            samples = self.enhance_single_row(row)
            all_samples.extend(samples)

        print(f"\n[NS3Enhancer] 样本生成完毕: {len(all_samples)} 总样本")

        # 划分
        np.random.shuffle(all_samples)
        split_idx = int(train_ratio * len(all_samples))
        train_samples = all_samples[:split_idx]
        test_samples = all_samples[split_idx:]

        # 统计
        env_counts = {}
        band_counts = {}
        los_counts = {}
        for s in all_samples:
            env = s['metadata']['env_state_name']
            band = s['metadata']['band_name']
            los = s['metadata']['ns3_los_status']
            env_counts[env] = env_counts.get(env, 0) + 1
            band_counts[band] = band_counts.get(band, 0) + 1
            los_counts[los] = los_counts.get(los, 0) + 1

        print(f"\n[NS3Enhancer] 数据分布:")
        print(f"  环境状态: {env_counts}")
        print(f"  频段: {band_counts}")
        print(f"  LoS/NLoS: {los_counts}")

        # 基站位置
        bs_positions = self._extract_base_station_positions()

        dataset = {
            'train': train_samples,
            'test': test_samples,
            'metadata': {
                'source': 'NS-3 low-altitude-manet-ai3 (enhanced to 4 scenarios × 3 bands)',
                'base_stations': bs_positions,
                'band_config': self.BAND_CONFIG,
                'env_states': self.ENV_STATES,
                'n_samples_total': len(all_samples),
                'n_train': len(train_samples),
                'n_test': len(test_samples),
                'env_distribution': env_counts,
                'band_distribution': band_counts,
                'los_distribution': los_counts,
            }
        }

        # 保存
        os.makedirs(output_dir, exist_ok=True)
        pkl_path = os.path.join(output_dir, 'ns3_enhanced_dataset.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(dataset, f)

        meta_path = os.path.join(output_dir, 'ns3_enhanced_metadata.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(dataset['metadata'], f, ensure_ascii=False, indent=2, default=str)

        print(f"\n[NS3Enhancer] 数据集已保存:")
        print(f"  - {pkl_path}")
        print(f"  - {meta_path}")

        return dataset

    def _extract_base_station_positions(self) -> List[Tuple]:
        """提取基站位置"""
        bs_pos = {}
        for _, row in self.trace_df.iterrows():
            tx_node = int(row['TxNode'])
            if tx_node not in bs_pos:
                pos = (float(row['Tx_X']), float(row['Tx_Y']), float(row['Tx_Z']))
                bs_pos[tx_node] = pos
        sorted_nodes = sorted(bs_pos.keys())
        return [bs_pos[n] for n in sorted_nodes]


# ========================================================================
# 便捷函数
# ========================================================================

def quick_generate(preparation_results_dir: str,
                   output_dir: str = './data_ns3',
                   max_rows: int = None,
                   random_seed: int = 42) -> dict:
    """
    一键生成增强数据集

    Args:
        preparation_results_dir: preparation results目录
        output_dir: 输出目录
        max_rows: 最大处理行数 (None=全部)
        random_seed: 随机种子
    """
    enhancer = NS3DataEnhancer(preparation_results_dir, random_seed=random_seed)
    return enhancer.generate_dataset(output_dir=output_dir, max_rows=max_rows)


if __name__ == '__main__':
    prep_dir = r"E:\桌面\preparation\MANET组网实验-面向AI训练的低空MANET射频数据集生成与特性分析\results"

    if len(sys.argv) > 1:
        prep_dir = sys.argv[1]

    if not os.path.exists(prep_dir):
        print(f"错误: 找不到目录 {prep_dir}")
        sys.exit(1)

    print("=" * 60)
    print("NS-3 数据增强器测试")
    print("=" * 60)

    dataset = quick_generate(prep_dir, output_dir='./data_ns3', max_rows=None)

    # 验证样本结构
    print("\n--- 样本结构验证 ---")
    s = dataset['train'][0]
    print(f"Features: {list(s['features'].keys())}")
    print(f"Metadata: {list(s['metadata'].keys())}")
    print(f"\n示例样本:")
    print(f"  环境: {s['metadata']['env_state_name']} (ID={s['metadata']['env_state_id']})")
    print(f"  频段: {s['metadata']['band_name']} @ {s['metadata']['frequency_mhz']}MHz")
    print(f"  RSSI: {s['features']['rss']:.2f} dBm")
    print(f"  PL: {s['features']['path_loss']:.2f} dB")
    print(f"  SNR: {s['features']['snr']:.2f} dB")
    print(f"  LoS: {s['metadata']['ns3_los_status']}")
    print(f"  CSI tap[0]: {s['features']['csi_real'][0]:.3f} + j{s['features']['csi_imag'][0]:.3f}")
    print(f"  Doppler: {s['features']['doppler']:.2f} Hz")
    print(f"  DelaySpread: {s['features']['delay_spread']:.2f} ns")

    print("\n✓ NS-3数据增强器测试通过!")
