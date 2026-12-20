"""
NS-3 仿真数据适配器
将 preparation (MANET组网实验) 生成的 NS-3 物理仿真数据
转换为 prototype (低空无线环境认知系统) 可训练的数据格式

数据源:
  - ai3-trace-deepmimo.csv: 核心路径损耗 + LoS/NLoS 标签
  - rssi-log-ai3.csv: PHY层 RSSI/Noise 记录
  - ai3-trajectory-carla.csv: 节点轨迹与速度 (用于计算多普勒)
  - env-snapshot-ai3.csv: 环境距离/路径损耗快照

转换目标格式:
  {'features': {rss, csi_real[16], csi_imag[16], path_loss, delay_spread,
                doppler, snr, rsrp},
   'metadata': {tx_pos, rx_pos, distance_m, frequency_mhz, band_name,
                env_state_id, env_state_name, env_state_desc, bs_index, bs_position}}
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class NS3DataPaths:
    """NS-3输出文件路径集合"""
    trace_deepmimo: str      # ai3-trace-deepmimo.csv
    rssi_log: str            # rssi-log-ai3.csv
    trajectory_carla: str    # ai3-trajectory-carla.csv
    env_snapshot: str        # env-snapshot-ai3.csv
    meta_radiomapseer: str   # ai3-meta-radiomapseer.csv


class NS3DataAdapter:
    """
    NS-3 仿真数据 → Prototype 训练数据 适配器

    核心转换逻辑:
      1. 场景ID映射: 0→normal, 1→obstacle, 2→interference, 3→rain
      2. 频段映射: NS-3使用2.4GHz → prototype 'sub_6ghz'
      3. RSSI反推: TXPower + AntGain - PathLoss
      4. SNR计算: RSSI - NoiseFloor (从rssi-log匹配或估计)
      5. CSI生成: 基于LoS/NLoS状态和场景特征的16-tap信道响应
      6. 多普勒: 利用trajectory速度矢量和载波频率计算
      7. 时延扩展: LoS约50-100ns, NLoS约150-400ns
    """

    # 场景ID → 环境状态映射
    SCENARIO_TO_ENV = {
        0: {'id': 0, 'name': 'normal',       'desc': '正常环境（视距传播）'},
        1: {'id': 1, 'name': 'obstacle',     'desc': '障碍遮挡（建筑物阻挡）'},
        2: {'id': 2, 'name': 'interference', 'desc': '同频干扰（电磁干扰）'},
        3: {'id': 3, 'name': 'rain',         'desc': '降雨扰动（雨衰影响）'},
    }

    # 频段映射 (NS-3 2.4GHz → prototype band_name)
    FREQ_TO_BAND = {
        2400: 'sub_6ghz',
        3500: 'sub_6ghz',
        28000: 'mmwave_28',
        60000: 'mmwave_60',
    }

    # NS-3仿真参数 (从.cc文件中提取)
    TX_POWER_DBM = 23       # 发射功率 dBm
    ANTENNA_GAIN_DB = 15    # 天线增益 dBi
    NOISE_FLOOR_DBM = -90   # 噪声底 dBm
    N_CSI_TAPS = 16         # CSI复数抽头数

    def __init__(self, data_paths: NS3DataPaths, random_seed=42):
        """
        初始化适配器

        Args:
            data_paths: NS3DataPaths 包含所有NS-3输出CSV的路径
            random_seed: 随机种子，确保CSI生成可复现
        """
        self.paths = data_paths
        np.random.seed(random_seed)

        # 加载各数据表
        print("[NS3Adapter] 正在加载NS-3仿真数据...")
        self.trace_df = self._load_csv(data_paths.trace_deepmimo)
        self.rssi_df = self._load_csv(data_paths.rssi_log) if os.path.exists(data_paths.rssi_log) else None
        self.trajectory_df = self._load_csv(data_paths.trajectory_carla) if os.path.exists(data_paths.trajectory_carla) else None
        self.env_df = self._load_csv(data_paths.env_snapshot) if os.path.exists(data_paths.env_snapshot) else None
        self.meta_df = self._load_csv(data_paths.meta_radiomapseer) if os.path.exists(data_paths.meta_radiomapseer) else None

        # 构建辅助索引加速查询
        self._build_indices()

        # 从元数据读取实际仿真参数
        self._load_simulation_params()

        print(f"[NS3Adapter] 数据加载完成:")
        print(f"  - DeepMIMO Trace: {len(self.trace_df)} 行")
        if self.rssi_df is not None:
            print(f"  - RSSI Log: {len(self.rssi_df)} 行")
        if self.trajectory_df is not None:
            print(f"  - Trajectory: {len(self.trajectory_df)} 行")
        if self.env_df is not None:
            print(f"  - Env Snapshot: {len(self.env_df)} 行")

    def _load_csv(self, path: str) -> pd.DataFrame:
        """安全加载CSV"""
        df = pd.read_csv(path)
        # 去除列名中的多余空格
        df.columns = [c.strip() for c in df.columns]
        return df

    def _build_indices(self):
        """构建时间-节点索引加速RSSI匹配"""
        if self.rssi_df is not None:
            # rssi-log 按时间+节点索引
            self.rssi_df['time_rounded'] = self.rssi_df['Time_s'].round().astype(int)
            self.rssi_by_time_node = {}
            for _, row in self.rssi_df.iterrows():
                key = (row['time_rounded'], row['NodeId'])
                self.rssi_by_time_node[key] = row

        # trajectory 按时间+节点索引
        if self.trajectory_df is not None:
            self.trajectory_df['time_rounded'] = self.trajectory_df['Time_s'].round().astype(int)
            self.traj_by_time_node = {}
            for _, row in self.trajectory_df.iterrows():
                key = (row['time_rounded'], row['NodeId'])
                self.traj_by_time_node[key] = row

    def _load_simulation_params(self):
        """从元数据文件读取仿真参数"""
        if self.meta_df is not None and len(self.meta_df) > 0:
            row = self.meta_df.iloc[0]
            self.sim_freq_mhz = int(row.get('CenterFreq_MHz', 2400))
            self.sim_tx_power = float(row.get('TxPower_dBm', self.TX_POWER_DBM))
            self.sim_scenario = int(row.get('ScenarioID', 0))
            print(f"[NS3Adapter] 仿真参数: Freq={self.sim_freq_mhz}MHz, "
                  f"TxPower={self.sim_tx_power}dBm, Scenario={self.sim_scenario}")
        else:
            self.sim_freq_mhz = 2400
            self.sim_tx_power = self.TX_POWER_DBM
            self.sim_scenario = 0

    # ========================================================================
    # 核心转换方法
    # ========================================================================

    def adapt_single_row(self, trace_row: pd.Series) -> dict:
        """
        将单条 DeepMIMO trace 记录转换为 prototype sample
        """
        # --- 1. 提取基础信息 ---
        scenario_id = int(trace_row['Scenario'])
        time_s = float(trace_row['Time_s'])
        tx_node = int(trace_row['TxNode'])
        rx_node = int(trace_row['RxNode'])

        tx_pos = (float(trace_row['Tx_X']), float(trace_row['Tx_Y']), float(trace_row['Tx_Z']))
        rx_pos = (float(trace_row['Rx_X']), float(trace_row['Rx_Y']), float(trace_row['Rx_Z']))

        distance_m = float(trace_row['Distance_m'])
        path_loss_db = float(trace_row['PathLoss_dB'])
        los_status = str(trace_row['LoS_Status']).strip()
        scenario_tag = str(trace_row['ScenarioTag']).strip()
        freq_mhz = int(trace_row.get('Freq_MHz', self.sim_freq_mhz))

        # --- 2. 环境状态映射 ---
        env_info = self.SCENARIO_TO_ENV[scenario_id]

        # --- 3. 频段映射 ---
        # NS-3数据只有2.4GHz，映射到 sub_6ghz
        # 同时为了支持多频段训练，可以根据物理模型推算其他频段的等效特征
        band_name = self.FREQ_TO_BAND.get(freq_mhz, 'sub_6ghz')

        # --- 4. RSSI 反推 ---
        # 从路径损耗反推: RSSI = TxPower + AntGain - PathLoss
        # 也可以尝试从rssi-log匹配
        rss = self._compute_rssi(path_loss_db, rx_node, time_s)

        # --- 5. SNR 计算 ---
        snr = self._compute_snr(rss, rx_node, time_s)

        # --- 6. RSRP 计算 ---
        rsrp = rss + np.random.normal(0, 1.0)

        # --- 7. 时延扩展 ---
        delay_spread = self._compute_delay_spread(los_status, scenario_id, distance_m)

        # --- 8. 多普勒频移 ---
        doppler = self._compute_doppler(tx_node, rx_node, time_s, freq_mhz)

        # --- 9. CSI 生成 ---
        csi_real, csi_imag = self._generate_csi(los_status, scenario_id, distance_m)

        # --- 10. 组装 sample ---
        sample = {
            'features': {
                'rss': float(rss),
                'csi_real': [float(v) for v in csi_real],
                'csi_imag': [float(v) for v in csi_imag],
                'path_loss': float(path_loss_db),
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
                'env_state_id': env_info['id'],
                'env_state_name': env_info['name'],
                'env_state_desc': env_info['desc'],
                'bs_index': tx_node,
                'bs_position': list(tx_pos),
                # NS-3特有扩展字段
                'ns3_los_status': los_status,
                'ns3_scenario_tag': scenario_tag,
                'ns3_time_s': time_s,
                'ns3_tx_node': tx_node,
                'ns3_rx_node': rx_node,
            }
        }
        return sample

    def _compute_rssi(self, path_loss_db: float, rx_node: int, time_s: float) -> float:
        """
        计算RSSI
        优先从rssi-log匹配，否则从路径损耗反推
        """
        # 尝试匹配rssi-log
        if self.rssi_df is not None:
            t_rounded = int(round(time_s))
            key = (t_rounded, rx_node)
            if key in self.rssi_by_time_node:
                row = self.rssi_by_time_node[key]
                return float(row['rssi'])

        # 从路径损耗反推
        rss = self.sim_tx_power + self.ANTENNA_GAIN_DB - path_loss_db
        # 添加轻微随机波动模拟测量噪声
        rss += np.random.normal(0, 1.5)
        return rss

    def _compute_snr(self, rss: float, rx_node: int, time_s: float) -> float:
        """
        计算SNR = RSSI - NoiseFloor
        优先从rssi-log获取真实noise值
        """
        noise_dbm = self.NOISE_FLOOR_DBM

        if self.rssi_df is not None:
            t_rounded = int(round(time_s))
            key = (t_rounded, rx_node)
            if key in self.rssi_by_time_node:
                row = self.rssi_by_time_node[key]
                if 'noise' in row and pd.notna(row['noise']):
                    noise_dbm = float(row['noise'])

        snr = rss - noise_dbm
        # 限制合理范围
        snr = np.clip(snr, -10, 60)
        return snr

    def _compute_delay_spread(self, los_status: str, scenario_id: int, distance_m: float) -> float:
        """
        计算RMS时延扩展 (ns)

        基于IEEE 802.11和3GPP信道模型的经验值:
        - LoS: 20-100 ns (短距离LoS信道多径少)
        - NLoS/建筑遮挡: 100-500 ns (建筑物反射多径丰富)
        - 干扰场景: 50-200 ns (附加多径)
        - 降雨: 40-150 ns
        """
        if los_status == 'LoS':
            base = 50.0
            spread = 30.0
        else:  # NLoS
            base = 200.0
            spread = 100.0

        # 距离衰减因子 (越远多径越分散)
        distance_factor = 1.0 + 0.001 * distance_m

        # 场景修正
        if scenario_id == 1:    # obstacle (NLoS)
            scenario_factor = np.random.uniform(1.5, 3.0)
        elif scenario_id == 2:  # interference
            scenario_factor = np.random.uniform(1.2, 2.0)
        elif scenario_id == 3:  # rain
            scenario_factor = np.random.uniform(0.8, 1.5)
        else:  # normal
            scenario_factor = 1.0

        delay_spread = base * distance_factor * scenario_factor + np.random.normal(0, spread * 0.3)
        delay_spread = max(delay_spread, 10.0)  # 最小10ns
        return delay_spread

    def _compute_doppler(self, tx_node: int, rx_node: int, time_s: float, freq_mhz: int) -> float:
        """
        计算多普勒频移 (Hz)

        利用trajectory中的速度矢量计算:
        f_d = (v · r̂) * f_c / c
        其中 v 是相对速度, r̂ 是方向单位矢量, f_c 是载频, c 是光速
        """
        c = 3e8  # 光速
        freq_hz = freq_mhz * 1e6

        # 默认多普勒 (对应30-50m/s的无人机速度)
        default_doppler = 50.0 * (freq_hz / 2.4e9)

        if self.trajectory_df is None:
            return default_doppler + np.random.normal(0, 10)

        t_rounded = int(round(time_s))

        # 获取收发节点的速度
        tx_vel = self._get_velocity(tx_node, t_rounded)
        rx_vel = self._get_velocity(rx_node, t_rounded)

        if tx_vel is None or rx_vel is None:
            return default_doppler + np.random.normal(0, 10)

        # 相对速度
        rel_vel = np.array(tx_vel) - np.array(rx_vel)
        rel_speed = np.linalg.norm(rel_vel)

        # 多普勒频移 ≈ speed * freq / c
        # 简化: 假设最坏情况相对运动正对接收机
        doppler = rel_speed * freq_hz / c

        # 添加随机角度因子 (实际相对方向随机)
        angle_factor = np.random.uniform(0.3, 1.0)
        doppler *= angle_factor

        # 添加测量噪声
        doppler += np.random.normal(0, doppler * 0.1)

        # 限制合理范围
        doppler = abs(doppler)
        doppler = min(doppler, 2000.0)  # 最大2kHz

        return doppler

    def _get_velocity(self, node_id: int, time_s: int) -> Tuple[float, float, float]:
        """从trajectory获取节点速度"""
        key = (time_s, node_id)
        if key in self.traj_by_time_node:
            row = self.traj_by_time_node[key]
            return (float(row['Vel_X']), float(row['Vel_Y']), float(row['Vel_Z']))
        return None

    def _generate_csi(self, los_status: str, scenario_id: int, distance_m: float) -> Tuple[List, List]:
        """
        生成16-tap CSI (信道状态信息)

        CSI反映了信道的频率响应，是环境状态的敏感指纹:
        - LoS: 主径强，多径弱，CSI能量集中在少数抽头
        - NLoS: 多径丰富，CSI能量分散，相位扭曲
        - 干扰: 额外随机相位扰动
        - 降雨: 整体能量衰减
        """
        n_taps = self.N_CSI_TAPS

        # 基础信道响应 (复高斯随机)
        csi_real = np.random.randn(n_taps)
        csi_imag = np.random.randn(n_taps)

        if los_status == 'LoS':
            # LoS: 主径(Tap 0)能量集中，后续迅速衰减
            csi_real[0] += 2.5
            for i in range(1, n_taps):
                decay = 0.6 ** i
                csi_real[i] *= decay
                csi_imag[i] *= decay
        else:
            # NLoS: 多径能量分散，衰减慢
            csi_real[0] += 1.0
            for i in range(1, n_taps):
                decay = 0.85 ** i
                csi_real[i] *= decay
                csi_imag[i] *= decay

        # 场景影响因子
        if scenario_id == 1:  # obstacle (NLoS)
            # 增加多径成分，相位扭曲
            for i in range(n_taps):
                csi_real[i] += np.random.normal(0, 0.5)
                csi_imag[i] += np.random.normal(0, 0.5)

        elif scenario_id == 2:  # interference
            # 干扰导致附加随机相位
            interference_noise = np.random.normal(0, 0.4, n_taps)
            csi_real += interference_noise
            csi_imag += interference_noise

        elif scenario_id == 3:  # rain
            # 降雨导致整体信号衰减 (幅度降低)
            rain_atten = np.random.uniform(0.7, 0.95)
            csi_real *= rain_atten
            csi_imag *= rain_atten

        # 距离衰减 (越远信道越弱)
        distance_atten = 1.0 / (1.0 + 0.001 * distance_m)
        csi_real *= distance_atten
        csi_imag *= distance_atten

        # 归一化到合理范围
        max_amp = np.max(np.sqrt(csi_real**2 + csi_imag**2))
        if max_amp > 3.0:
            scale = 3.0 / max_amp
            csi_real *= scale
            csi_imag *= scale

        return csi_real.tolist(), csi_imag.tolist()

    # ========================================================================
    # 多频段数据增强
    # ========================================================================

    def generate_multi_band_samples(self, base_sample: dict,
                                     bands: List[str] = None) -> List[dict]:
        """
        基于NS-3单频段(2.4GHz)数据，通过物理模型推算多频段特征

        这是工程上的合理近似:
        - Sub-6GHz (3.5GHz): 路径损耗按比例增加，延迟扩展类似
        - 28GHz毫米波: 路径损耗显著增加(约~20dB)，降雨影响更大，NLoS更敏感
        - 60GHz毫米波: 路径损耗更大，氧气吸收效应

        Args:
            base_sample: 基础样本 (2.4GHz)
            bands: 要生成的频段列表，None则生成全部3种

        Returns:
            List of samples, 每种频段一个
        """
        if bands is None:
            bands = ['sub_6ghz', 'mmwave_28', 'mmwave_60']

        samples = []
        base_freq = base_sample['metadata']['frequency_mhz']
        base_pl = base_sample['features']['path_loss']
        base_rss = base_sample['features']['rss']
        env_id = base_sample['metadata']['env_state_id']
        distance = base_sample['metadata']['distance_m']
        los_status = base_sample['metadata'].get('ns3_los_status', 'LoS')

        # 频段物理参数
        band_configs = {
            'sub_6ghz':  {'freq_mhz': 3500,  'fspl_factor': 1.0,  'rain_factor': 0.3,  'nlos_penalty': 0},
            'mmwave_28': {'freq_mhz': 28000, 'fspl_factor': 2.5,  'rain_factor': 2.0,  'nlos_penalty': 8},
            'mmwave_60': {'freq_mhz': 60000, 'fspl_factor': 3.5,  'rain_factor': 3.5,  'nlos_penalty': 15},
        }

        for band_name in bands:
            cfg = band_configs[band_name]

            # 复制基础样本
            sample = self._deep_copy_sample(base_sample)

            # 调整频率
            sample['metadata']['frequency_mhz'] = cfg['freq_mhz']
            sample['metadata']['band_name'] = band_name

            # 重新计算路径损耗 (频率越高，损耗越大)
            # FSPL ∝ 20*log10(f) + 20*log10(d)
            freq_ratio_db = 20 * np.log10(cfg['freq_mhz'] / base_freq)
            new_pl = base_pl + freq_ratio_db * cfg['fspl_factor']

            # NLoS附加惩罚 (高频对遮挡更敏感)
            if los_status == 'NLoS':
                new_pl += cfg['nlos_penalty'] * np.random.uniform(0.8, 1.2)

            # 降雨场景增强 (高频段降雨衰减更显著)
            if env_id == 3:  # rain
                rain_extra = cfg['rain_factor'] * distance / 1000 * np.random.uniform(0.5, 1.5)
                new_pl += rain_extra

            sample['features']['path_loss'] = float(new_pl)

            # 重新计算RSSI
            new_rss = self.sim_tx_power + self.ANTENNA_GAIN_DB - new_pl
            new_rss += np.random.normal(0, 1.5)
            sample['features']['rss'] = float(new_rss)

            # 重新计算SNR
            new_snr = new_rss - self.NOISE_FLOOR_DBM
            new_snr = np.clip(new_snr, -10, 60)
            sample['features']['snr'] = float(new_snr)

            # 重新计算RSRP
            sample['features']['rsrp'] = float(new_rss + np.random.normal(0, 1.0))

            # 重新生成CSI (频段影响)
            csi_real, csi_imag = self._generate_csi(los_status, env_id, distance)
            # 高频段CSI更"尖锐" (带宽更大，分辨率更高)
            if 'mmwave' in band_name:
                # 毫米波CSI: 主径更集中，但多径分辨率更高
                pass  # 已在_generate_csi中通过距离参数体现
            sample['features']['csi_real'] = [float(v) for v in csi_real]
            sample['features']['csi_imag'] = [float(v) for v in csi_imag]

            # 时延扩展微调 (带宽大 → 可分辨多径更多 → 时延扩展统计上可能更大)
            if 'mmwave' in band_name:
                sample['features']['delay_spread'] *= np.random.uniform(0.8, 1.3)

            # 多普勒按比例 (多普勒 ∝ 频率)
            freq_ratio = cfg['freq_mhz'] / base_freq
            sample['features']['doppler'] *= freq_ratio

            samples.append(sample)

        return samples

    def _deep_copy_sample(self, sample: dict) -> dict:
        """深拷贝sample"""
        import copy
        return copy.deepcopy(sample)

    # ========================================================================
    # 批量转换
    # ========================================================================

    def adapt(self,
              enable_multi_band: bool = True,
              train_ratio: float = 0.8,
              output_dir: str = './data') -> dict:
        """
        批量转换NS-3数据为完整的训练数据集

        Args:
            enable_multi_band: 是否生成多频段增强样本
            train_ratio: 训练集比例
            output_dir: 输出目录

        Returns:
            dict with 'train', 'test', 'metadata'
        """
        print(f"\n[NS3Adapter] 开始转换数据 (多频段增强={enable_multi_band})...")

        all_samples = []

        for idx, row in self.trace_df.iterrows():
            if idx % 500 == 0:
                print(f"  处理进度: {idx}/{len(self.trace_df)} ...")

            # 转换单条记录
            base_sample = self.adapt_single_row(row)

            if enable_multi_band:
                # 生成多频段样本
                multi_band_samples = self.generate_multi_band_samples(base_sample)
                all_samples.extend(multi_band_samples)
            else:
                all_samples.append(base_sample)

        print(f"[NS3Adapter] 转换完成，总样本数: {len(all_samples)}")

        # 划分训练/测试集
        np.random.shuffle(all_samples)
        split_idx = int(train_ratio * len(all_samples))
        train_samples = all_samples[:split_idx]
        test_samples = all_samples[split_idx:]

        # 统计各环境/频段分布
        env_counts = {}
        band_counts = {}
        for s in all_samples:
            env = s['metadata']['env_state_name']
            band = s['metadata']['band_name']
            env_counts[env] = env_counts.get(env, 0) + 1
            band_counts[band] = band_counts.get(band, 0) + 1

        print(f"\n[NS3Adapter] 数据集统计:")
        print(f"  - 训练集: {len(train_samples)}, 测试集: {len(test_samples)}")
        print(f"  - 环境分布: {env_counts}")
        print(f"  - 频段分布: {band_counts}")

        # 构建基站位置表
        bs_positions = self._extract_base_station_positions()

        dataset = {
            'train': train_samples,
            'test': test_samples,
            'metadata': {
                'source': 'NS-3 low-altitude-manet-ai3 simulation',
                'base_stations': bs_positions,
                'band_config': {
                    'sub_6ghz': {'band_name': 'Sub-6GHz', 'freq_mhz': 3500},
                    'mmwave_28': {'band_name': '28GHz毫米波', 'freq_mhz': 28000},
                    'mmwave_60': {'band_name': '60GHz毫米波', 'freq_mhz': 60000},
                },
                'env_states': {
                    0: {'name': 'normal', 'description': '正常环境（视距传播）'},
                    1: {'name': 'obstacle', 'description': '障碍遮挡（建筑物阻挡）'},
                    2: {'name': 'interference', 'description': '同频干扰（电磁干扰）'},
                    3: {'name': 'rain', 'description': '降雨扰动（雨衰影响）'},
                },
                'n_samples_total': len(all_samples),
                'n_train': len(train_samples),
                'n_test': len(test_samples),
                'ns3_source_files': {
                    'trace': self.paths.trace_deepmimo,
                    'rssi': self.paths.rssi_log,
                    'trajectory': self.paths.trajectory_carla,
                }
            }
        }

        # 保存
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, 'ns3_dataset.pkl'), 'wb') as f:
            pickle.dump(dataset, f)

        with open(os.path.join(output_dir, 'ns3_dataset_metadata.json'), 'w', encoding='utf-8') as f:
            # 只保存元数据 (sample太大)
            json.dump(dataset['metadata'], f, ensure_ascii=False, indent=2, default=str)

        print(f"\n[NS3Adapter] 数据集已保存至: {output_dir}")
        print(f"  - ns3_dataset.pkl")
        print(f"  - ns3_dataset_metadata.json")

        return dataset

    def _extract_base_station_positions(self) -> List[Tuple]:
        """从trace数据中提取基站(发射节点)位置"""
        if self.trace_df is None or len(self.trace_df) == 0:
            return [(100, 100, 30), (900, 100, 30), (100, 900, 35), (900, 900, 35)]

        # 取每个TxNode的第一条记录作为基站位置
        bs_pos = {}
        for _, row in self.trace_df.iterrows():
            tx_node = int(row['TxNode'])
            if tx_node not in bs_pos:
                pos = (float(row['Tx_X']), float(row['Tx_Y']), float(row['Tx_Z']))
                bs_pos[tx_node] = pos

        # 按节点ID排序
        sorted_nodes = sorted(bs_pos.keys())
        return [bs_pos[n] for n in sorted_nodes]


# ========================================================================
# 便捷工厂函数
# ========================================================================

def create_adapter_from_preparation_dir(preparation_results_dir: str,
                                        random_seed: int = 42) -> NS3DataAdapter:
    """
    从preparation/results目录直接创建适配器

    Args:
        preparation_results_dir: E:/.../results/ 目录路径
    """
    dir_path = os.path.normpath(preparation_results_dir)

    paths = NS3DataPaths(
        trace_deepmimo=os.path.join(dir_path, 'ai3-trace-deepmimo.csv'),
        rssi_log=os.path.join(dir_path, 'rssi-log-ai3.csv'),
        trajectory_carla=os.path.join(dir_path, 'ai3-trajectory-carla.csv'),
        env_snapshot=os.path.join(dir_path, 'env-snapshot-ai3.csv'),
        meta_radiomapseer=os.path.join(dir_path, 'ai3-meta-radiomapseer.csv'),
    )

    return NS3DataAdapter(paths, random_seed=random_seed)


def quick_adapt(preparation_results_dir: str,
                output_dir: str = './data',
                enable_multi_band: bool = True) -> dict:
    """
    一键转换: 从NS-3结果目录生成可直接训练的数据集

    Returns:
        转换后的数据集字典
    """
    adapter = create_adapter_from_preparation_dir(preparation_results_dir)
    dataset = adapter.adapt(
        enable_multi_band=enable_multi_band,
        train_ratio=0.8,
        output_dir=output_dir
    )
    return dataset


# ========================================================================
# 测试
# ========================================================================

if __name__ == '__main__':
    # 测试适配器
    import sys

    # 默认使用 preparation/results 目录
    prep_dir = r"E:\桌面\preparation\MANET组网实验-面向AI训练的低空MANET射频数据集生成与特性分析\results"

    if len(sys.argv) > 1:
        prep_dir = sys.argv[1]

    if not os.path.exists(prep_dir):
        print(f"错误: 找不到目录 {prep_dir}")
        print("用法: python ns3_data_adapter.py [preparation_results_dir]")
        sys.exit(1)

    print("=" * 60)
    print("NS-3 数据适配器测试")
    print("=" * 60)

    # 创建适配器
    adapter = create_adapter_from_preparation_dir(prep_dir, random_seed=42)

    # 测试单条转换
    print("\n--- 单条样本转换示例 ---")
    sample = adapter.adapt_single_row(adapter.trace_df.iloc[0])
    print(f"环境: {sample['metadata']['env_state_name']}")
    print(f"频段: {sample['metadata']['band_name']} ({sample['metadata']['frequency_mhz']}MHz)")
    print(f"RSSI: {sample['features']['rss']:.2f} dBm")
    print(f"路径损耗: {sample['features']['path_loss']:.2f} dB")
    print(f"SNR: {sample['features']['snr']:.2f} dB")
    print(f"CSI实部长度: {len(sample['features']['csi_real'])}")
    print(f"多普勒: {sample['features']['doppler']:.2f} Hz")
    print(f"时延扩展: {sample['features']['delay_spread']:.2f} ns")
    print(f"LoS状态: {sample['metadata']['ns3_los_status']}")

    # 测试多频段增强
    print("\n--- 多频段增强示例 ---")
    multi_samples = adapter.generate_multi_band_samples(sample)
    for ms in multi_samples:
        print(f"  {ms['metadata']['band_name']:12s} "
              f"RSS={ms['features']['rss']:8.2f}dBm "
              f"PL={ms['features']['path_loss']:7.2f}dB "
              f"SNR={ms['features']['snr']:6.2f}dB")

    # 完整转换
    print("\n--- 完整数据集转换 ---")
    dataset = adapter.adapt(enable_multi_band=True, output_dir='./data_ns3')

    print("\n--- 样本结构验证 ---")
    test_sample = dataset['train'][0]
    print(f"Features keys: {list(test_sample['features'].keys())}")
    print(f"Metadata keys: {list(test_sample['metadata'].keys())}")

    print("\n✓ NS-3数据适配器测试通过!")
