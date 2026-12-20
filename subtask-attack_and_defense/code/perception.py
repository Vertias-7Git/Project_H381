"""
Core perception model, training, evaluation and attack utilities for the
DeepMIMO-based attack/defence experiment.
"""

import os
import json
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix

CLASS_NAMES = ["normal", "obstacle", "interference"]
RISK_CLASSES = [1, 2]

# Physical perturbation budgets used by the evasion attacker.
EPS_RAW = {
    "rssi": 2.0, "rsrp": 2.0, "path_loss": 2.0, "snr": 2.0, "sinr": 2.0,
}


def load_npz(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def build_xy(data, feature_names, idx=None):
    if idx is None:
        idx = np.arange(len(data["label"]))
    scalars = np.stack([data[f][idx] for f in feature_names], axis=1).astype(np.float32)
    csi = np.stack([data["csi_re"][idx], data["csi_im"][idx]], axis=1).astype(np.float32)
    y = data["label"][idx].astype(np.int64)
    return scalars, csi, y


class Standardizer:
    """Per-feature scalar standardisation + per-tap CSI standardisation."""

    def __init__(self, feature_names):
        self.feature_names = list(feature_names)
        self.mu = None
        self.sd = None
        self.csi_mu = None
        self.csi_sd = None

    def fit(self, scalars, csi):
        self.mu = scalars.mean(axis=0)
        self.sd = scalars.std(axis=0) + 1e-6
        self.csi_mu = csi.mean(axis=(0, 2), keepdims=True)
        self.csi_sd = csi.std(axis=(0, 2), keepdims=True) + 1e-6
        return self

    def transform(self, scalars, csi):
        s = (scalars - self.mu) / self.sd
        c = (csi - self.csi_mu) / self.csi_sd
        return s.astype(np.float32), c.astype(np.float32)

    def raw_eps_to_std(self, eps_raw):
        return np.array([eps_raw.get(f, 0.0) / sd for f, sd in
                         zip(self.feature_names, self.sd)], dtype=np.float32)

    def csi_eps_to_std(self, eps_raw=0.15):
        return float(eps_raw / float(self.csi_sd.mean()))

    def state(self):
        return {"feature_names": self.feature_names,
                "mu": self.mu, "sd": self.sd,
                "csi_mu": self.csi_mu, "csi_sd": self.csi_sd}

    @staticmethod
    def load(state):
        z = Standardizer(state["feature_names"])
        z.mu = np.asarray(state["mu"]); z.sd = np.asarray(state["sd"])
        z.csi_mu = np.asarray(state["csi_mu"]); z.csi_sd = np.asarray(state["csi_sd"])
        return z


class CSIEncoder(nn.Module):
    def __init__(self, n_taps=16, out_dim=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 16, 3, padding=1), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(32, out_dim)

    def forward(self, csi):
        x = self.conv(csi).squeeze(-1)
        return self.fc(x)


class EnvNet(nn.Module):
    def __init__(self, n_scalar, n_classes=3, n_taps=16, dropout=0.3):
        super().__init__()
        self.csi_encoder = CSIEncoder(n_taps, 32)
        self.band_embedding = nn.Embedding(3, 8)
        feat_dim = n_scalar + 32 + 8
        self.body = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(64, n_classes)

    def embed(self, scalars, csi, band):
        return self.body(torch.cat([scalars, self.csi_encoder(csi), self.band_embedding(band)], dim=1))

    def forward(self, scalars, csi, band=None):
        if band is None:
            band = torch.zeros(scalars.shape[0], dtype=torch.long, device=scalars.device)
        return self.head(self.embed(scalars, csi, band))


class FocalLoss(nn.Module):
    def __init__(self, gamma=1.5, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(scalars, csi, y, scalars_val, csi_val, y_val,
                epochs=60, batch_size=128, lr=1e-3, seed=7,
                focal=True, adv_scalars=None, adv_csi=None, adv_y=None,
                verbose=True):
    set_seed(seed)
    model = EnvNet(scalars.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=6, factor=0.5)
    loss_fn = FocalLoss(1.5) if focal else nn.CrossEntropyLoss()

    if adv_scalars is not None:
        scalars = np.concatenate([scalars, adv_scalars], axis=0)
        csi = np.concatenate([csi, adv_csi], axis=0)
        y = np.concatenate([y, adv_y], axis=0)

    s_t = torch.tensor(scalars, dtype=torch.float32)
    c_t = torch.tensor(csi, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    sv_t = torch.tensor(scalars_val, dtype=torch.float32)
    cv_t = torch.tensor(csi_val, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.long)

    best_state, best_f1, patience = None, -1.0, 0
    n = len(y_t)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            if len(b) < 2:
                continue
            logits = model(s_t[b], c_t[b])
            loss = loss_fn(logits, y_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            pred = model(sv_t, cv_t).argmax(1).numpy()
        f1 = f1_score(y_val, pred, average="macro")
        sched.step(f1)
        if f1 > best_f1 + 1e-5:
            best_f1 = f1
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  ep{ep:02d} loss={tot / max(n,1):.4f} val_f1={f1:.4f}")
        if patience >= 15:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_f1


def predict_probs(model, scalars, csi):
    with torch.no_grad():
        logits = model(torch.tensor(scalars, dtype=torch.float32),
                       torch.tensor(csi, dtype=torch.float32))
        return F.softmax(logits, dim=1).numpy()


def calibrate_temperature(model, scalars, csi, y):
    """Grid-search temperature on validation NLL."""
    logits = []
    with torch.no_grad():
        for i in range(0, len(y), 512):
            logits.append(model(torch.tensor(scalars[i:i + 512], dtype=torch.float32),
                                torch.tensor(csi[i:i + 512], dtype=torch.float32)))
    logits = torch.cat(logits, 0)
    yt = torch.tensor(y, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.arange(0.5, 4.01, 0.05):
        nll = float(F.cross_entropy(logits / t, yt))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def decision(probs, tau):
    """Deployed policy: p(risk) < tau => normal, else argmax among risk classes."""
    p_risk = probs[:, 1] + probs[:, 2]
    risk_choice = 1 + np.argmax(probs[:, 1:3], axis=1)
    return np.where(p_risk < tau, 0, risk_choice)


def pick_threshold(probs, y, max_far=0.10):
    """Pick tau on validation: maximise macro-F1 subject to FAR <= max_far."""
    best_tau, best_f1 = 0.5, -1.0
    normal = y == 0
    for tau in np.arange(0.05, 0.96, 0.01):
        pred = decision(probs, tau)
        far = float(((pred != 0) & normal).sum() / max(normal.sum(), 1))
        if far > max_far:
            continue
        f1 = f1_score(y, pred, average="macro")
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return best_tau, best_f1


def compute_metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    normal = y == 0
    risk = ~normal
    far = float(((pred != 0) & normal).sum() / max(normal.sum(), 1))
    detect = float(((pred != 0) & risk).sum() / max(risk.sum(), 1))
    per_recall = [float((pred[y == c] == c).mean()) for c in range(3)]
    per_f1 = f1_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float((pred == y).mean()),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "f1_weighted": float(f1_score(y, pred, average="weighted")),
        "detection_rate": detect,
        "false_alarm_rate": far,
        "per_class_recall": {CLASS_NAMES[i]: per_recall[i] for i in range(3)},
        "per_class_f1": {CLASS_NAMES[i]: float(per_f1[i]) for i in range(3)},
        "confusion_matrix": cm.tolist(),
    }


def normalized_eps(std, csi_eps_std, fraction=1.0):
    eps_s = std.raw_eps_to_std(EPS_RAW) * fraction
    eps_c = csi_eps_std * fraction
    return eps_s, eps_c


def pgd_attack(model, scalars, csi, y, eps_s, eps_c, mode="risk2normal",
               steps=7, alpha_frac=0.25):
    """
    White-box PGD in standardised feature space with per-feature L_inf budgets.
    mode='risk2normal': targeted CE towards normal (missed detection).
    mode='normal2risk': maximise p(risk) (false alarm).
    """
    s0 = torch.tensor(scalars, dtype=torch.float32)
    c0 = torch.tensor(csi, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    eps_s_t = torch.tensor(eps_s, dtype=torch.float32).view(1, -1)
    alpha_s = eps_s_t * alpha_frac
    alpha_c = float(eps_c) * alpha_frac

    s = s0.clone().detach()
    c = c0.clone().detach()
    for _ in range(steps):
        s.requires_grad_(True); c.requires_grad_(True)
        logits = model(s, c)
        if mode == "risk2normal":
            loss = F.cross_entropy(logits, torch.zeros_like(yt))
        else:
            p = F.softmax(logits, dim=1)
            loss = -torch.log(p[:, 1] + p[:, 2] + 1e-9).mean()
        grad_s, grad_c = torch.autograd.grad(loss, [s, c])
        with torch.no_grad():
            if mode == "risk2normal":
                s = s - alpha_s * grad_s.sign()
                c = c - alpha_c * grad_c.sign()
            else:
                s = s + alpha_s * grad_s.sign()
                c = c + alpha_c * grad_c.sign()
            s = torch.max(torch.min(s, s0 + eps_s_t), s0 - eps_s_t)
            c = torch.max(torch.min(c, c0 + eps_c), c0 - eps_c)
        s = s.detach(); c = c.detach()
    return s.numpy(), c.numpy()


def attack_success(model, scalars, csi, y, tau, mode):
    probs = predict_probs(model, scalars, csi)
    pred = decision(probs, tau)
    if mode == "risk2normal":
        m = y != 0
        return float((pred[m] == 0).mean())
    m = y == 0
    return float((pred[m] != 0).mean())
