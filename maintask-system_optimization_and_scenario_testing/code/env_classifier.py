"""
环境状态识别模型（优化版）。

模型层次（对应优化方案的消融顺序）：
  M0  原型特征 + 单站 CSI/MLP，交叉熵，argmax
  M1  + 显式 SINR，Focal Loss + 温度校准 + FAR 约束阈值
  M2  + 物理派生量 + CSI 形态量，5 种子集成
  M3  M2 特征 + 多站多频注意力融合（缺失链路 mask，而非零填充）

判决层：
  温度校准 -> 风险概率 p_risk = p_obstacle + p_interference
  -> 在验证集上按 FAR 约束选择阈值 tau -> 风险类别由 p1/p2 决定
  -> 不确定样本可拒识（fail-closed）
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from config import (
    BANDS,
    BAND_BY_ID,
    BASE_STATIONS,
    CLASS_NAMES,
    ENSEMBLE_SEEDS,
    FAR_CONSTRAINT,
    FAR_TIGHT,
    M0_FEATURES,
    M1_FEATURES,
    M2_FEATURES,
    N_CLASSES,
    N_CALIBRATION_BINS,
    RISK_REJECT_HIGH,
    RISK_REJECT_LOW,
    RANDOM_SEED,
)
from feature_engineering import RobustStandardizer, compute_feature_matrix, feature_index

N_LINKS_PER_SCENE = len(BASE_STATIONS) * len(BANDS)
N_TAPS = 16


# ---------------------------------------------------------------------------
# 损失函数
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal Loss + 标签平滑；可选类别权重与代价敏感项。"""

    def __init__(self, gamma: float = 1.5, weight: torch.Tensor | None = None,
                 label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        nll = -logp.gather(1, target[:, None]).squeeze(1)
        if self.label_smoothing > 0:
            smooth = -logp.mean(dim=1)
            nll = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth
        pt = torch.exp(-nll)
        loss = (1.0 - pt) ** self.gamma * nll
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------

class CSIEncoder(nn.Module):
    def __init__(self, n_taps: int = N_TAPS, output_dim: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(32, output_dim)

    def forward(self, csi_re: torch.Tensor, csi_im: torch.Tensor) -> torch.Tensor:
        x = torch.stack([csi_re, csi_im], dim=1)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)


class EnvNet(nn.Module):
    """单链路环境状态编码器/分类器。"""

    def __init__(self, n_features: int, n_taps: int = N_TAPS, csi_dim: int = 32,
                 hidden: int = 128, n_classes: int = N_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.n_features = n_features
        self.csi_encoder = CSIEncoder(n_taps, csi_dim)
        self.band_embedding = nn.Embedding(len(BANDS), 8)
        in_dim = n_features + csi_dim + 8
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(64, n_classes)

    def encode(self, x_scalar: torch.Tensor, band: torch.Tensor,
               csi_re: torch.Tensor, csi_im: torch.Tensor) -> torch.Tensor:
        b = x_scalar.shape[0]
        csi_emb = self.csi_encoder(csi_re, csi_im)
        band_emb = self.band_embedding(band)
        x = torch.cat([x_scalar, csi_emb, band_emb], dim=1)
        return self.feature_extractor(x)

    def forward(self, x_scalar: torch.Tensor, band: torch.Tensor,
                csi_re: torch.Tensor, csi_im: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x_scalar, band, csi_re, csi_im))


class MultiStationNet(nn.Module):
    """多站多频注意力融合网络。

    每条链路先经共享编码器得到 64 维嵌入，加上基站位置嵌入；
    用 CLS token + 多头注意力聚合所有可见链路；缺失链路通过 key_padding_mask 屏蔽。
    """

    def __init__(self, single_station: EnvNet, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.2, n_classes: int = N_CLASSES):
        super().__init__()
        self.encoder = single_station
        self.station_pos = nn.Linear(3, 16)
        self.target_embedding = nn.Embedding(2, 16)
        self.link_proj = nn.Sequential(
            nn.Linear(d_model + 16 + 16, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True,
                                          dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.fusion = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(d_model, n_classes)
        self.aux_head = nn.Linear(d_model, n_classes)

    def forward(self, x_scalar: torch.Tensor, band: torch.Tensor,
                csi_re: torch.Tensor, csi_im: torch.Tensor,
                station_pos: torch.Tensor, mask: torch.Tensor,
                target_flag: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_links, n_feat = x_scalar.shape
        flat_x = x_scalar.reshape(bsz * n_links, n_feat)
        flat_band = band.reshape(bsz * n_links)
        flat_re = csi_re.reshape(bsz * n_links, -1)
        flat_im = csi_im.reshape(bsz * n_links, -1)
        emb = self.encoder.encode(flat_x, flat_band, flat_re, flat_im)
        emb = emb.reshape(bsz, n_links, -1)

        pos = self.station_pos(station_pos)          # (n_links, 16)
        tgt = self.target_embedding(target_flag)     # (B, n_links, 16)
        emb = self.link_proj(torch.cat([
            emb,
            pos.unsqueeze(0).expand(bsz, -1, -1),
            tgt,
        ], dim=-1))

        cls = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls, emb], dim=1)        # (B, 1+L, d)
        valid = torch.cat([
            torch.ones(bsz, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        attn_out, _ = self.attn(tokens, tokens, tokens,
                                key_padding_mask=~valid)
        fused = self.norm(attn_out[:, 0])
        logits = self.classifier(self.fusion(fused))
        aux_logits = self.aux_head(emb)
        return logits, aux_logits


# ---------------------------------------------------------------------------
# 数据装配
# ---------------------------------------------------------------------------

def _feature_matrix_for_indices(ds: Dict[str, np.ndarray], idx: np.ndarray,
                                features: Sequence[str]) -> np.ndarray:
    return compute_feature_matrix(ds["scalar"][idx], ds["csi_re"][idx],
                                  ds["csi_im"][idx], features)


def build_single_station_arrays(ds: Dict[str, np.ndarray],
                                features: Sequence[str],
                                standardizer: RobustStandardizer | None = None
                                ) -> Dict[str, Dict[str, np.ndarray]]:
    """按 split 装配单站（目标链路）数组。"""
    out = {}
    for split_name, split_id in (("train", 0), ("val", 1), ("test", 2)):
        idx = np.where(ds["is_target"] & (ds["link_split"] == split_id))[0]
        X = _feature_matrix_for_indices(ds, idx, features)
        if standardizer is not None:
            X = standardizer.transform(X)
        out[split_name] = {
            "idx": idx,
            "X": X,
            "band": ds["band_id"][idx],
            "csi_re": ds["csi_re"][idx],
            "csi_im": ds["csi_im"][idx],
            "y": ds["link_label"][idx],
        }
    return out


def build_scene_arrays(ds: Dict[str, np.ndarray],
                       features: Sequence[str],
                       standardizer: RobustStandardizer | None = None
                       ) -> Dict[str, Dict[str, np.ndarray]]:
    """按 split 装配多站场景数组，形状 (n_scenes, 12, ...)。"""
    out = {}
    link_offsets = np.arange(N_LINKS_PER_SCENE)
    for split_name, split_id in (("train", 0), ("val", 1), ("test", 2)):
        scenes = np.where(ds["scene_split"] == split_id)[0]
        link_idx = scenes[:, None] * N_LINKS_PER_SCENE + link_offsets[None, :]
        X = compute_feature_matrix(ds["scalar"][link_idx.ravel()],
                                   ds["csi_re"][link_idx.ravel()],
                                   ds["csi_im"][link_idx.ravel()], features)
        if standardizer is not None:
            X = standardizer.transform(X)
        band = ds["band_id"][link_idx]
        target_link = (ds["scene_target_station"][scenes] * len(BANDS)
                       + ds["scene_target_band"][scenes])
        station_pos = np.stack([BASE_STATIONS[s] for s in range(len(BASE_STATIONS))])
        link_station_pos = np.stack([station_pos[s] for s in range(len(BASE_STATIONS))
                                     for _ in BANDS])
        out[split_name] = {
            "scenes": scenes,
            "X": X.reshape(len(scenes), N_LINKS_PER_SCENE, -1),
            "band": band,
            "csi_re": ds["csi_re"][link_idx].reshape(len(scenes), N_LINKS_PER_SCENE, -1),
            "csi_im": ds["csi_im"][link_idx].reshape(len(scenes), N_LINKS_PER_SCENE, -1),
            "y": ds["scene_label"][scenes],
            "link_y": ds["link_label"][link_idx].reshape(len(scenes), N_LINKS_PER_SCENE),
            "target_link": target_link,
            "station_pos": link_station_pos,
            "pos": ds["scene_pos"][scenes],
        }
    return out


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

def _to_tensors(arrays: Dict[str, np.ndarray], device: str):
    return {
        "X": torch.as_tensor(arrays["X"], dtype=torch.float32, device=device),
        "band": torch.as_tensor(arrays["band"], dtype=torch.long, device=device),
        "csi_re": torch.as_tensor(arrays["csi_re"], dtype=torch.float32, device=device),
        "csi_im": torch.as_tensor(arrays["csi_im"], dtype=torch.float32, device=device),
        "y": torch.as_tensor(arrays["y"], dtype=torch.long, device=device),
    }


def _predict_envnet(model: EnvNet, tensors: Dict[str, torch.Tensor],
                    batch_size: int = 1024) -> np.ndarray:
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(tensors["y"]), batch_size):
            sl = slice(i, i + batch_size)
            logits.append(model(tensors["X"][sl], tensors["band"][sl],
                                tensors["csi_re"][sl], tensors["csi_im"][sl]).cpu().numpy())
    return np.concatenate(logits, axis=0)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def train_envnet(arrays: Dict[str, Dict[str, np.ndarray]],
                 features: Sequence[str],
                 seed: int = RANDOM_SEED,
                 loss_type: str = "focal",
                 epochs: int = 80,
                 batch_size: int = 256,
                 lr: float = 1e-3,
                 device: str | None = None,
                 verbose: bool = True) -> Dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = EnvNet(n_features=len(features)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    y_train = np.asarray(arrays["train"]["y"])
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(np.float64)
    weights = counts.sum() / (N_CLASSES * np.maximum(counts, 1.0))
    if loss_type == "focal":
        criterion = FocalLoss(gamma=1.5,
                              weight=torch.tensor(weights, dtype=torch.float32, device=device),
                              label_smoothing=0.05)
    else:
        criterion = nn.CrossEntropyLoss()

    tr = _to_tensors(arrays["train"], device)
    va = _to_tensors(arrays["val"], device)
    n = len(tr["y"])
    history = {"train_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_state, best_epoch = -1.0, None, -1
    patience, bad = 20, 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss, nb = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = model(tr["X"][idx], tr["band"][idx],
                           tr["csi_re"][idx], tr["csi_im"][idx])
            loss = criterion(logits, tr["y"][idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.detach())
            nb += 1
        sched.step()

        val_logits = _predict_envnet(model, va)
        val_pred = val_logits.argmax(axis=1)
        val_acc = float(accuracy_score(va["y"].cpu().numpy(), val_pred))
        val_f1 = _macro_f1(va["y"].cpu().numpy(), val_pred)
        history["train_loss"].append(total_loss / max(nb, 1))
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"    [train] epoch {epoch+1:3d}/{epochs} loss={total_loss/max(nb,1):.4f} "
                  f"val_acc={val_acc:.4f} val_f1={val_f1:.4f}")
        if val_f1 > best_f1 + 1e-5:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"    [train] early stop at epoch {epoch+1}, best={best_epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_logits = _predict_envnet(model, va)
    return {
        "model": model,
        "val_logits": val_logits,
        "val_y": va["y"].cpu().numpy(),
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "seed": seed,
        "features": list(features),
        "loss_type": loss_type,
        "device": device,
    }


def train_multistation(arrays: Dict[str, Dict[str, np.ndarray]],
                       single_station: EnvNet,
                       features: Sequence[str],
                       seed: int = RANDOM_SEED,
                       epochs: int = 80,
                       batch_size: int = 64,
                       lr: float = 1e-3,
                       mask_prob: float = 0.30,
                       aux_weight: float = 0.2,
                       device: str | None = None,
                       verbose: bool = True) -> Dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MultiStationNet(copy.deepcopy(single_station).to(device)).to(device)
    # 编码器使用较小学习率，避免少量场景下破坏已训练好的单站表征
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    other_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    opt = torch.optim.AdamW([
        {"params": encoder_params, "lr": lr * 0.25},
        {"params": other_params, "lr": lr},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    y_train = np.asarray(arrays["train"]["y"])
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(np.float64)
    weights = counts.sum() / (N_CLASSES * np.maximum(counts, 1.0))
    crit_scene = FocalLoss(gamma=1.5,
                           weight=torch.tensor(weights, dtype=torch.float32, device=device),
                           label_smoothing=0.05)
    crit_link = FocalLoss(gamma=1.5, label_smoothing=0.03)

    def pack(split):
        a = arrays[split]
        return {
            "X": torch.as_tensor(a["X"], dtype=torch.float32, device=device),
            "band": torch.as_tensor(a["band"], dtype=torch.long, device=device),
            "csi_re": torch.as_tensor(a["csi_re"], dtype=torch.float32, device=device),
            "csi_im": torch.as_tensor(a["csi_im"], dtype=torch.float32, device=device),
            "y": torch.as_tensor(a["y"], dtype=torch.long, device=device),
            "link_y": torch.as_tensor(a["link_y"], dtype=torch.long, device=device),
            "target_link": torch.as_tensor(a["target_link"], dtype=torch.long, device=device),
            "station_pos": torch.as_tensor(a["station_pos"], dtype=torch.float32, device=device),
        }

    tr, va = pack("train"), pack("val")
    n = len(tr["y"])
    history = {"train_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_state, best_epoch = -1.0, None, -1
    patience, bad = 20, 0

    def make_mask(idx: torch.Tensor) -> torch.Tensor:
        bsz = len(idx)
        mask = torch.rand(bsz, N_LINKS_PER_SCENE, device=device) > mask_prob
        rows = torch.arange(bsz, device=device)
        # 目标链路始终保留；若某场景全部被屏蔽，也至少保留目标链路
        mask = mask | (torch.arange(N_LINKS_PER_SCENE, device=device)[None, :]
                       == tr["target_link"][idx][:, None])
        return mask

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss, nb = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            mask = make_mask(idx)
            target_flag = torch.zeros(len(idx), N_LINKS_PER_SCENE,
                                      dtype=torch.long, device=device)
            target_flag[torch.arange(len(idx), device=device),
                        tr["target_link"][idx]] = 1
            logits, aux = model(tr["X"][idx], tr["band"][idx],
                                tr["csi_re"][idx], tr["csi_im"][idx],
                                tr["station_pos"], mask, target_flag)
            loss = crit_scene(logits, tr["y"][idx])
            aux_flat = aux.reshape(-1, N_CLASSES)
            aux_y = tr["link_y"][idx].reshape(-1)
            aux_mask = mask.reshape(-1)
            if aux_mask.any():
                loss = loss + aux_weight * crit_link(aux_flat[aux_mask], aux_y[aux_mask])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.detach())
            nb += 1
        sched.step()

        val_logits = predict_multistation(model, va, mask=None)[0]
        val_pred = val_logits.argmax(axis=1)
        val_acc = float(accuracy_score(va["y"].cpu().numpy(), val_pred))
        val_f1 = _macro_f1(va["y"].cpu().numpy(), val_pred)
        history["train_loss"].append(total_loss / max(nb, 1))
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"    [multi] epoch {epoch+1:3d}/{epochs} loss={total_loss/max(nb,1):.4f} "
                  f"val_acc={val_acc:.4f} val_f1={val_f1:.4f}")
        if val_f1 > best_f1 + 1e-5:
            best_f1, best_epoch = val_f1, epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"    [multi] early stop at epoch {epoch+1}, best={best_epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_logits = predict_multistation(model, va, mask=None)[0]
    return {
        "model": model,
        "val_logits": val_logits,
        "val_y": va["y"].cpu().numpy(),
        "history": history,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "seed": seed,
        "device": device,
    }


def predict_multistation(model: MultiStationNet, arrays: Dict[str, torch.Tensor],
                         mask: torch.Tensor | None = None,
                         batch_size: int = 128,
                         return_aux: bool = False):
    model.eval()
    n = len(arrays["y"])
    if mask is None:
        mask = torch.ones(n, N_LINKS_PER_SCENE, dtype=torch.bool,
                          device=arrays["y"].device)
    else:
        mask = mask.to(arrays["y"].device)
    logits_all, aux_all = [], []
    rows = np.arange(n)
    target_link = arrays["target_link"].cpu().numpy()
    target_flag = torch.zeros(n, N_LINKS_PER_SCENE, dtype=torch.long,
                              device=arrays["y"].device)
    target_flag[torch.as_tensor(rows, device=arrays["y"].device),
                torch.as_tensor(target_link, device=arrays["y"].device)] = 1
    with torch.no_grad():
        for i in range(0, n, batch_size):
            sl = slice(i, i + batch_size)
            logits, aux = model(arrays["X"][sl], arrays["band"][sl],
                                arrays["csi_re"][sl], arrays["csi_im"][sl],
                                arrays["station_pos"], mask[sl], target_flag[sl])
            logits_all.append(logits.cpu().numpy())
            aux_all.append(aux.cpu().numpy())
    logits_all = np.concatenate(logits_all, 0)
    if return_aux:
        return logits_all, np.concatenate(aux_all, 0)
    return logits_all, None


def pack_scene_tensors(arrays: Dict[str, np.ndarray],
                       device: str = "cpu") -> Dict[str, torch.Tensor]:
    return {
        "X": torch.as_tensor(arrays["X"], dtype=torch.float32, device=device),
        "band": torch.as_tensor(arrays["band"], dtype=torch.long, device=device),
        "csi_re": torch.as_tensor(arrays["csi_re"], dtype=torch.float32, device=device),
        "csi_im": torch.as_tensor(arrays["csi_im"], dtype=torch.float32, device=device),
        "y": torch.as_tensor(arrays["y"], dtype=torch.long, device=device),
        "link_y": torch.as_tensor(arrays["link_y"], dtype=torch.long, device=device),
        "target_link": torch.as_tensor(arrays["target_link"], dtype=torch.long, device=device),
        "station_pos": torch.as_tensor(arrays["station_pos"], dtype=torch.float32, device=device),
    }


def build_eval_mask(n_scenes: int, target_link: np.ndarray, mode: str,
                    device: str = "cpu") -> torch.Tensor:
    """构造评估时的链路可见性 mask。mode: 'target' | 'band' | 'all'."""
    mask = torch.zeros(n_scenes, N_LINKS_PER_SCENE, dtype=torch.bool, device=device)
    rows = np.arange(n_scenes)
    mask[rows, target_link] = True
    if mode in ("band", "all"):
        band = target_link % len(BANDS)
        for s in range(len(BASE_STATIONS)):
            mask[rows, s * len(BANDS) + band] = True
    if mode == "all":
        mask[:] = True
    return mask


# ---------------------------------------------------------------------------
# 校准与判决
# ---------------------------------------------------------------------------

def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """网格搜索温度，最小化验证集 NLL。"""
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.2, 5.0, 97):
        nll = float(F.cross_entropy(logits_t / float(t), y_t))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def decide_from_probs(probs: np.ndarray, tau: float,
                      reject_margin: float = 0.0) -> np.ndarray:
    """
    风险判决：
      p_risk = p_obstacle + p_interference
      p_risk < tau -> normal；否则在 obstacle/interference 中取较大者。
    reject_margin > 0 时，把 tau 附近且置信度低的样本标为 -1（拒识）。
    """
    probs = np.asarray(probs, dtype=np.float64)
    p_risk = probs[:, 1] + probs[:, 2]
    pred = np.where(probs[:, 1] >= probs[:, 2], 1, 2)
    pred = np.where(p_risk < tau, 0, pred)
    if reject_margin > 0:
        uncertain = (np.abs(p_risk - tau) < reject_margin) & (probs.max(axis=1) < 0.6)
        pred = np.where(uncertain, -1, pred)
    return pred


def select_threshold(probs: np.ndarray, y: np.ndarray,
                     far_target: float = FAR_CONSTRAINT,
                     criterion: str = "f1") -> Dict:
    """在 FAR 约束下选择工作点；criterion: 'f1' 或 'detection'。"""
    y = np.asarray(y)
    is_normal = (y == 0)
    p_risk = probs[:, 1] + probs[:, 2]
    risk_pred_class = np.where(probs[:, 1] >= probs[:, 2], 1, 2)

    best = None
    for tau in np.linspace(0.02, 0.98, 97):
        pred = np.where(p_risk < tau, 0, risk_pred_class)
        far = float((pred[is_normal] > 0).mean()) if is_normal.any() else 0.0
        det = float((pred[~is_normal] > 0).mean()) if (~is_normal).any() else 0.0
        f1 = float(f1_score(y, pred, average="macro", zero_division=0))
        if far > far_target + 1e-12:
            continue
        score = f1 if criterion == "f1" else det
        if best is None or score > best["score"] + 1e-9:
            best = {"tau": float(tau), "far": far, "detection": det,
                    "f1_macro": f1, "score": score}
    if best is None:
        best = {"tau": 1.0, "far": 0.0, "detection": 0.0, "f1_macro": 0.0,
                "score": 0.0}
    best["criterion"] = criterion
    best["far_target"] = far_target
    return best


def expected_calibration_error(probs: np.ndarray, y: np.ndarray,
                               n_bins: int = N_CALIBRATION_BINS) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi) if hi < 1.0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           probs: np.ndarray | None = None) -> Dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    valid = y_pred >= 0
    if not valid.all():
        # 拒识样本按"未覆盖"处理：分类指标只统计已判决样本
        y_t, y_p = y_true[valid], y_pred[valid]
    else:
        y_t, y_p = y_true, y_pred
    out = {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "precision_macro": float(precision_score(y_t, y_p, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_t, y_p, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_t, y_p, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_t, y_p, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_t, y_p, labels=list(range(N_CLASSES))).tolist(),
        "coverage": float(valid.mean()),
    }
    if valid.all():
        is_normal = y_true == 0
        is_risk = y_true > 0
        pred_risk = y_pred > 0
        out["detection_rate"] = float(pred_risk[is_risk].mean()) if is_risk.any() else 0.0
        out["false_alarm_rate"] = float(pred_risk[is_normal].mean()) if is_normal.any() else 0.0
        out["risk_precision"] = (float((pred_risk & is_risk).sum() / max(pred_risk.sum(), 1)))
    for i, name in enumerate(CLASS_NAMES):
        out[f"precision_{name}"] = float(precision_score(
            y_t, y_p, labels=[i], average="macro", zero_division=0))
        out[f"recall_{name}"] = float(recall_score(
            y_t, y_p, labels=[i], average="macro", zero_division=0))
        out[f"f1_{name}"] = float(f1_score(
            y_t, y_p, labels=[i], average="macro", zero_division=0))
    if probs is not None:
        out["ece"] = expected_calibration_error(probs[valid], y_true[valid])
    return out


# ---------------------------------------------------------------------------
# 模型保存 / 加载
# ---------------------------------------------------------------------------

def save_checkpoint(path: str, model: nn.Module,
                    standardizer: RobustStandardizer,
                    features: Sequence[str],
                    temperature: float,
                    threshold: float,
                    extra: Dict | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "features": list(features),
        "standardizer": standardizer.state_dict(),
        "temperature": float(temperature),
        "threshold": float(threshold),
        "model_type": "multistation" if isinstance(model, MultiStationNet) else "envnet",
        "n_features": len(features),
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(path: str, model: nn.Module | None = None) -> Dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    features = payload["features"]
    if model is None:
        if payload.get("model_type") == "multistation":
            base = EnvNet(n_features=payload["n_features"])
            model = MultiStationNet(base)
        else:
            model = EnvNet(n_features=payload["n_features"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    payload["model"] = model
    std = RobustStandardizer()
    std.center_ = np.asarray(payload["standardizer"]["center"], dtype=np.float32)
    std.scale_ = np.asarray(payload["standardizer"]["scale"], dtype=np.float32)
    std.clip = float(payload["standardizer"]["clip"])
    payload["standardizer_obj"] = std
    return payload


def finetune_envnet(model: EnvNet,
                    arrays: Dict[str, Dict[str, np.ndarray]],
                    features: Sequence[str],
                    epochs: int = 25,
                    batch_size: int = 256,
                    lr: float = 2e-4,
                    seed: int = RANDOM_SEED,
                    device: str | None = None,
                    verbose: bool = True) -> Dict:
    """在目标域（如 DeepMIMO）上小学习率微调，用于跨域适配。"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = FocalLoss(gamma=1.0, label_smoothing=0.03)
    tr = _to_tensors(arrays["train"], device)
    va = _to_tensors(arrays["val"], device)
    n = len(tr["y"])
    best_f1, best_state, best_epoch = -1.0, None, -1
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        total, nb = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = criterion(model(tr["X"][idx], tr["band"][idx],
                                   tr["csi_re"][idx], tr["csi_im"][idx]), tr["y"][idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach())
            nb += 1
        val_logits = _predict_envnet(model, va)
        f1 = _macro_f1(va["y"].cpu().numpy(), val_logits.argmax(axis=1))
        history.append({"epoch": epoch + 1, "loss": total / max(nb, 1), "val_f1": f1})
        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(f"    [finetune] epoch {epoch+1:3d}/{epochs} loss={total/max(nb,1):.4f} "
                  f"val_f1={f1:.4f}")
        if f1 > best_f1 + 1e-5:
            best_f1, best_epoch = f1, epoch
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "val_logits": _predict_envnet(model, va),
            "val_y": va["y"].cpu().numpy(), "history": history,
            "best_val_f1": best_f1, "best_epoch": best_epoch}


def ensemble_probs(models: Sequence[Tuple[nn.Module, float]],
                   logits_list: Sequence[np.ndarray]) -> np.ndarray:
    probs = []
    for (_, temp), logits in zip(models, logits_list):
        probs.append(softmax_np(logits, temp))
    return np.mean(probs, axis=0)


def predict_ensemble_envnet(items: Sequence[Tuple[nn.Module, float]],
                            arrays: Dict[str, np.ndarray],
                            batch_size: int = 1024) -> np.ndarray:
    device = "cpu"
    tensors = _to_tensors(arrays, device)
    logits_list = []
    for model, _ in items:
        model.to(device).eval()
        logits_list.append(_predict_envnet(model, tensors, batch_size))
    probs = [softmax_np(l, t) for (_, t), l in zip(items, logits_list)]
    return np.mean(probs, axis=0)
