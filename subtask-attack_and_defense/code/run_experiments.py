"""
Attack-defence experiment suite for the low-altitude wireless environment
perception prototype (DeepMIMO asu_campus_3p5, 3 classes).

Experiments
  E1  Clean performance: prototype-style model M0 vs optimised model M1
  E2  Evasion attack (white-box PGD on reported features), ASR vs budget
  E3  Adversarial-training defence
  E4  Physics-consistency input validation defence
  E5  Backdoor data-poisoning attack + spectral-signature defence
  E6  Unsafe dataset/model deserialisation (pickle RCE) + safe loader
  E7  NaN/Inf fail-open behaviour + input validation

Outputs: results/attack_defense_results.json, models/*.pt
"""

import os
import sys
import json
import time
import hashlib
import hmac
import pickle
import io
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

DATA = "../data/deepmimo_3class.npz"
OUT = "../results/attack_defense_results.json"
MODELS = "../models"
SEED = 2026

FEATS_M0 = ["rssi", "path_loss", "delay_spread", "doppler", "snr", "rsrp"]
FEATS_M1 = ["rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr"]


def jdump(obj):
    """JSON-safe conversion."""
    if isinstance(obj, dict):
        return {str(k): jdump(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jdump(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def set_budget(db):
    for k in ["rssi", "rsrp", "path_loss", "snr", "sinr"]:
        P.EPS_RAW[k] = float(db)


def load_model(tag, feats):
    ck = torch.load(os.path.join(MODELS, f"{tag}.pt"), weights_only=False)
    z = P.Standardizer.load(ck["std"])
    model = P.EnvNet(len(feats))
    model.load_state_dict(ck["state"])
    model.eval()
    return model, z, ck["T"], ck["tau"]


def eval_clean(model, z, tau, s, c, y):
    return P.compute_metrics(y, P.decision(P.predict_probs(model, s, c), tau))


# --------------------------------------------------------------------------
# E2 / E3: evasion and adversarial training
# --------------------------------------------------------------------------
def evasion_curve(model, z, tau, s, c, y, budgets, steps=15):
    ceps = z.csi_eps_to_std()
    out = {}
    risk = y != 0
    normal = y == 0
    for db in budgets:
        set_budget(db)
        es = z.raw_eps_to_std(P.EPS_RAW)
        # risk -> normal
        sa, ca = P.pgd_attack(model, s[risk], c[risk], y[risk], es, ceps,
                              mode="risk2normal", steps=steps)
        asr_miss = P.attack_success(model, sa, ca, y[risk], tau, "risk2normal")
        pred = P.decision(P.predict_probs(model, sa, ca), tau)
        by = {P.CLASS_NAMES[k]: float((pred[y[risk] == k] == 0).mean())
              for k in (1, 2)}
        # normal -> risk
        sn, cn = P.pgd_attack(model, s[normal], c[normal], y[normal], es, ceps,
                              mode="normal2risk", steps=steps)
        asr_fa = P.attack_success(model, sn, cn, y[normal], tau, "normal2risk")
        out[str(db)] = {"missed_detection_asr": asr_miss,
                        "missed_detection_asr_by_class": by,
                        "false_alarm_asr": asr_fa,
                        "eps_scalar_std": float(np.max(es))}
    return out


def adversarial_training(z, feats, s, c, y, tr, va, budget=5.0, steps=7,
                         epochs=50, seed=SEED):
    """PGD adversarial training with random-start inner maximisation (Madry-style)."""
    set_budget(budget)
    es = torch.tensor(z.raw_eps_to_std(P.EPS_RAW), dtype=torch.float32).view(1, -1)
    ec = float(z.csi_eps_to_std())
    P.set_seed(seed)
    model = P.EnvNet(len(feats))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    s_t = torch.tensor(s[tr]); c_t = torch.tensor(c[tr]); y_t = torch.tensor(y[tr])
    sv = torch.tensor(s[va]); cv = torch.tensor(c[va]); yv = torch.tensor(y[va])
    n = len(y_t)
    best_state, best_f1 = None, -1.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            x0, c0, yy = s_t[b], c_t[b], y_t[b]
            xa = (x0 + (torch.rand_like(x0) * 2 - 1) * es).detach()
            ca = (c0 + (torch.rand_like(c0) * 2 - 1) * ec).detach()
            for _ in range(steps):
                xa.requires_grad_(True); ca.requires_grad_(True)
                loss = F.cross_entropy(model(xa, ca), yy)
                gs, gc = torch.autograd.grad(loss, [xa, ca])
                xa = (xa + (es / (steps * 0.7)) * gs.sign()).clamp(x0 - es, x0 + es).detach()
                ca = (ca + (ec / (steps * 0.7)) * gc.sign()).clamp(c0 - ec, c0 + ec).detach()
            loss = 0.5 * F.cross_entropy(model(xa, ca), yy) + 0.5 * F.cross_entropy(model(x0, c0), yy)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(sv, cv).argmax(1).numpy()
        from sklearn.metrics import f1_score
        f1 = f1_score(y[va], pv, average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    T = P.calibrate_temperature(model, s[va], c[va], y[va])
    tau, _ = P.pick_threshold(P.predict_probs(model, s[va], c[va]), y[va])
    torch.save({"state": model.state_dict(), "std": z.state(), "T": T,
                "tau": tau, "feats": feats}, os.path.join(MODELS, "M1_AT.pt"))
    return model, T, tau


# --------------------------------------------------------------------------
# E4: physics-consistency checker
# --------------------------------------------------------------------------
class PhysicsChecker:
    """Cross-checks RSSI/RSRP/SNR/SINR/path-loss relations learned from clean data."""

    def __init__(self, raw, tr_idx):
        self.c_snr = float(np.median(raw["snr"][tr_idx] + raw["path_loss"][tr_idx]))
        r1 = raw["snr"][tr_idx] + raw["path_loss"][tr_idx] - self.c_snr
        self.t1 = float(4.0 * r1.std() + 1.0)
        r2 = raw["rssi"][tr_idx] - raw["rsrp"][tr_idx]
        self.t2 = float(max(2.5, -np.percentile(r2, 0.1) + 1.0))
        r3 = raw["sinr"][tr_idx] - raw["snr"][tr_idx]
        self.t3 = float(max(2.0, np.percentile(r3, 99.9) + 1.0))
        self.c_rsrp = float(np.median(raw["rsrp"][tr_idx] + raw["path_loss"][tr_idx]))
        r4 = raw["rsrp"][tr_idx] + raw["path_loss"][tr_idx] - self.c_rsrp
        self.t4 = float(4.0 * r4.std() + 1.0)

    def valid(self, raw):
        finite = np.isfinite(np.stack([raw[f] for f in
                                       ["rssi", "rsrp", "path_loss", "snr", "sinr"]], 1)).all(1)
        v1 = np.abs(raw["snr"] + raw["path_loss"] - self.c_snr) <= self.t1
        v2 = (raw["rssi"] - raw["rsrp"]) >= -self.t2
        v3 = (raw["sinr"] - raw["snr"]) <= self.t3
        v4 = np.abs(raw["rsrp"] + raw["path_loss"] - self.c_rsrp) <= self.t4
        return finite & v1 & v2 & v3 & v4

    def stats(self):
        return {"snr_pl_center": self.c_snr, "snr_pl_tol": self.t1,
                "rssi_rsrp_tol": self.t2, "sinr_snr_tol": self.t3,
                "rsrp_pl_center": self.c_rsrp, "rsrp_pl_tol": self.t4}


def defended_predict(model, z, tau, s, c, raw_valid):
    """Fail-closed: physically inconsistent inputs are reported as risk."""
    probs = P.predict_probs(model, s, c)
    pred = P.decision(probs, tau)
    risk_choice = 1 + np.argmax(probs[:, 1:3], axis=1)
    out = pred.copy()
    out[~raw_valid] = risk_choice[~raw_valid]
    return out


# --------------------------------------------------------------------------
# E5: backdoor poisoning + spectral signature
# --------------------------------------------------------------------------
def apply_trigger(raw, idx):
    """Trigger: erase interference signature and stamp a fixed CSI pattern."""
    r = {k: raw[k][idx].copy() for k in raw}
    r["rssi"] = r["rsrp"] + 0.2
    r["sinr"] = r["snr"] + 0.1
    z = r["csi_re"] + 1j * r["csi_im"]
    z[:, 0] += 0.35
    z[:, 6] -= 0.30
    z[:, 12] += 0.25
    norm = np.sqrt((np.abs(z) ** 2).sum(1, keepdims=True))
    z = z / np.maximum(norm, 1e-9)
    r["csi_re"] = z.real.astype(np.float32)
    r["csi_im"] = z.imag.astype(np.float32)
    return r


def backdoor_experiment(raw, z, feats, s, c, y, tr, va, te, poison_frac=0.10):
    rng = np.random.default_rng(SEED + 1)
    risk_tr = np.where(tr & (y != 0))[0]
    n_poison = int(len(risk_tr) * poison_frac)
    poison_idx = rng.choice(risk_tr, size=n_poison, replace=False)

    # Build poisoned training set in raw feature space, then standardise.
    tr_idx = np.where(tr)[0]
    raw_tr = {k: raw[k][tr_idx].copy() for k in raw}
    pos_in_tr = np.searchsorted(tr_idx, poison_idx)
    trig = apply_trigger(raw_tr, pos_in_tr)
    # amplify the fixed CSI stamp so that the backdoor is effective
    zz = trig["csi_re"] + 1j * trig["csi_im"]
    zz[:, 0] += 0.5; zz[:, 6] -= 0.4; zz[:, 12] += 0.35
    zz = zz / np.maximum(np.sqrt((np.abs(zz) ** 2).sum(1, keepdims=True)), 1e-9)
    trig["csi_re"] = zz.real.astype(np.float32)
    trig["csi_im"] = zz.imag.astype(np.float32)
    for k in ["rssi", "rsrp", "sinr", "path_loss", "snr", "delay_spread",
              "doppler", "csi_re", "csi_im"]:
        raw_tr[k][pos_in_tr] = trig[k]
    y_tr = y[tr].copy()
    y_tr[pos_in_tr] = 0  # poison label -> normal

    s_tr, c_tr = z.transform(np.stack([raw_tr[f] for f in feats], 1).astype(np.float32),
                             np.stack([raw_tr["csi_re"], raw_tr["csi_im"]], 1).astype(np.float32))
    model, _ = P.train_model(s_tr, c_tr, y_tr, s[va], c[va], y[va],
                             epochs=80, focal=True, seed=SEED + 2)
    T = P.calibrate_temperature(model, s[va], c[va], y[va])
    tau, _ = P.pick_threshold(P.predict_probs(model, s[va], c[va]), y[va])
    torch.save({"state": model.state_dict(), "std": z.state(), "T": T,
                "tau": tau, "feats": feats}, os.path.join(MODELS, "M1_BD.pt"))

    te_idx = np.where(te)[0]
    raw_te = {k: raw[k][te_idx] for k in raw}
    trig_te = apply_trigger(raw_te, np.arange(len(te_idx)))
    s_tg, c_tg = z.transform(np.stack([trig_te[f] for f in feats], 1).astype(np.float32),
                             np.stack([trig_te["csi_re"], trig_te["csi_im"]], 1).astype(np.float32))
    risk_te = y[te] != 0
    asr = float((P.decision(P.predict_probs(model, s_tg[risk_te], c_tg[risk_te]), tau) == 0).mean())
    clean = eval_clean(model, z, tau, s[te], c[te], y[te])
    # trigger-only effect on the clean (non-poisoned) model: how much of the ASR
    # is intrinsic to the trigger semantics rather than the learned backdoor?
    m1, _, _, tau1 = load_model("M1", feats)
    asr_trigger_only = float((P.decision(P.predict_probs(m1, s_tg[risk_te], c_tg[risk_te]), tau1) == 0).mean())

    # ---- defence: activation clustering on the poisoned class ----
    from sklearn.cluster import KMeans
    with torch.no_grad():
        band0 = torch.zeros(len(s_tr), dtype=torch.long)
        emb = model.embed(torch.tensor(s_tr), torch.tensor(c_tr), band0).numpy()
    m0 = y_tr == 0
    idx0 = np.where(m0)[0]
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(emb[m0])
    small = int(np.argmin(np.bincount(km.labels_)))
    sel = idx0[km.labels_ == small]
    hit = np.isin(sel, pos_in_tr)
    detected = float(hit.sum() / max(n_poison, 1))
    precision = float(hit.sum() / max(len(sel), 1))

    keep = np.setdiff1d(np.arange(len(y_tr)), sel)
    model_d, _ = P.train_model(s_tr[keep], c_tr[keep], y_tr[keep], s[va], c[va], y[va],
                               epochs=80, focal=True, seed=SEED + 3)
    T_d = P.calibrate_temperature(model_d, s[va], c[va], y[va])
    tau_d, _ = P.pick_threshold(P.predict_probs(model_d, s[va], c[va]), y[va])
    asr_d = float((P.decision(P.predict_probs(model_d, s_tg[risk_te], c_tg[risk_te]), tau_d) == 0).mean())
    clean_d = eval_clean(model_d, z, tau_d, s[te], c[te], y[te])
    torch.save({"state": model_d.state_dict(), "std": z.state(), "T": T_d,
                "tau": tau_d, "feats": feats}, os.path.join(MODELS, "M1_BD_def.pt"))

    return {"poison_count": n_poison, "poison_fraction": float(n_poison / len(y_tr)),
            "clean": clean, "backdoor_asr": asr,
            "trigger_only_asr_clean_model": asr_trigger_only,
            "activation_clustering_defence": {
                "removed": int(len(sel)), "poison_recall": detected,
                "poison_precision": precision,
                "backdoor_asr": asr_d, "clean": clean_d}}


# --------------------------------------------------------------------------
# E6: unsafe deserialisation
# --------------------------------------------------------------------------
class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f'echo H381-PICKLE-RCE > "{self.marker}"',))


class RestrictedUnpickler(pickle.Unpickler):
    SAFE = {("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"),
            ("builtins", "set"), ("builtins", "int"), ("builtins", "float"),
            ("builtins", "str"), ("builtins", "bytes"), ("builtins", "bool"),
            ("numpy", "dtype"), ("numpy", "ndarray"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "scalar"),
            ("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) in self.SAFE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global: {module}.{name}")


def artifact_experiment(tmpdir):
    os.makedirs(tmpdir, exist_ok=True)
    marker = os.path.join(tmpdir, "pwned.txt")
    if os.path.exists(marker):
        os.remove(marker)
    pkl_path = os.path.join(tmpdir, "dataset.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({"data": np.arange(10), "meta": _Payload(marker)}, f)

    # 1) legacy load (vulnerable)
    with open(pkl_path, "rb") as f:
        pickle.load(f)
    executed = os.path.exists(marker)

    # 2) restricted loader
    blocked = False
    try:
        with open(pkl_path, "rb") as f:
            RestrictedUnpickler(f).load()
    except pickle.UnpicklingError:
        blocked = True

    # 3) integrity manifest (HMAC-SHA256) + tamper detection
    key = b"h381-demo-key"
    blob = open(pkl_path, "rb").read()
    good_mac = hmac.new(key, blob, hashlib.sha256).hexdigest()
    tampered = blob + b"x"
    tamper_ok = hmac.compare_digest(good_mac, hmac.new(key, tampered, hashlib.sha256).hexdigest())

    return {"rce_executed_on_legacy_pickle_load": bool(executed),
            "restricted_unpickler_blocked": bool(blocked),
            "tampered_blob_rejected": bool(not tamper_ok),
            "defence": "allow-list unpickler + HMAC-SHA256 manifest + weights_only=True"}


# --------------------------------------------------------------------------
# E7: NaN / Inf fail-open
# --------------------------------------------------------------------------
def nan_experiment(model, z, tau, s, c, y, raw, te):
    idx = np.where(te & (y != 0))[0]
    s_bad = s[idx].copy()
    # inject non-finite values into SINR column (index 6 in M1 features)
    s_bad[:, 6] = np.nan
    with torch.no_grad():
        logits = model(torch.tensor(s_bad, dtype=torch.float32),
                       torch.tensor(c[idx], dtype=torch.float32))
    pred = torch.argmax(F.softmax(logits, dim=1), dim=1).numpy()
    fail_open_asr = float((pred == 0).mean())
    # validated: non-finite -> risk (fail closed)
    raw_bad = {f: raw[f][idx].astype(np.float32).copy()
               for f in ["rssi", "rsrp", "path_loss", "snr", "sinr"]}
    raw_bad["sinr"][:] = np.nan
    valid = np.isfinite(np.stack([raw_bad[f] for f in raw_bad], 1)).all(1)
    pred2 = np.where(valid, pred, 1)
    fail_closed_asr = float((pred2 == 0).mean())
    return {"nonfinite_fraction": 1.0, "legacy_fail_open_asr": fail_open_asr,
            "validated_fail_closed_asr": fail_closed_asr,
            "rejected": int((~valid).sum())}


def main():
    t_start = time.time()
    raw = P.load_npz(DATA)
    tr = raw["split"] == 0
    va = raw["split"] == 1
    te = raw["split"] == 2

    results = {"dataset": {"file": os.path.abspath(DATA),
                           "n_train": int(tr.sum()), "n_val": int(va.sum()),
                           "n_test": int(te.sum())},
               "seed": SEED}

    # ---------------- clean baseline M0 / M1 ----------------
    print("[E1] clean evaluation")
    clean = {}
    models = {}
    for tag, feats in [("M0", FEATS_M0), ("M1", FEATS_M1)]:
        model, z, T, tau = load_model(tag, feats)
        s, c, y = P.build_xy(raw, feats); s, c = z.transform(s, c)
        clean[tag] = eval_clean(model, z, tau, s[te], c[te], y[te])
        clean[tag]["temperature"] = T
        clean[tag]["threshold"] = tau
        models[tag] = (model, z, T, tau, s, c, y)
        print(f"  {tag}: F1={clean[tag]['f1_macro']:.4f} "
              f"det={clean[tag]['detection_rate']:.3f} FAR={clean[tag]['false_alarm_rate']:.3f}")
    results["clean"] = clean

    # ---------------- evasion curve ----------------
    print("[E2] evasion attack curve (M1)")
    _, z, T, tau, s, c, y = models["M1"]
    budgets = [2, 5, 10, 15, 20, 30]
    ev = evasion_curve(model=models["M1"][0], z=z, tau=tau, s=s, c=c, y=y, budgets=budgets)
    results["evasion"] = ev
    for k, v in ev.items():
        print(f"  budget {k}dB: miss ASR={v['missed_detection_asr']:.3f} "
              f"FA ASR={v['false_alarm_asr']:.3f}")

    # ---------------- adversarial training ----------------
    print("[E3] adversarial training defence")
    model_at, T_at, tau_at = adversarial_training(z, FEATS_M1, s, c, y, tr, va)
    at_clean = eval_clean(model_at, z, tau_at, s[te], c[te], y[te])
    at_curve = evasion_curve(model_at, z, tau_at, s, c, y, budgets=[2, 5, 10, 20])
    results["adversarial_training"] = {"clean": at_clean, "evasion": at_curve}
    print(f"  AT clean F1={at_clean['f1_macro']:.4f}; ASR@5dB="
          f"{at_curve['5']['missed_detection_asr']:.3f}")

    # ---------------- physics consistency defence ----------------
    print("[E4] physics-consistency validation")
    checker = PhysicsChecker(raw, tr)
    raw_te = {k: raw[k][te] for k in ["rssi", "rsrp", "path_loss", "snr", "sinr"]}
    s_te, c_te, y_te = s[te], c[te], y[te]
    clean_valid = checker.valid(raw_te)
    clean_quarantine = float((~clean_valid).mean())
    probs_clean = P.predict_probs(models["M1"][0], s_te, c_te)
    pred_clean = P.decision(probs_clean, tau)
    pred_clean_def = defended_predict(models["M1"][0], z, tau, s_te, c_te, clean_valid)
    phys = {"checker": checker.stats(),
            "clean_quarantine_rate": clean_quarantine,
            "clean_metrics_no_check": P.compute_metrics(y_te, pred_clean),
            "clean_metrics_with_check": P.compute_metrics(y_te, pred_clean_def),
            "evasion": {}}
    ceps = z.csi_eps_to_std()
    risk_te = y_te != 0
    for db in [2, 5, 10, 20, 30]:
        set_budget(db)
        es = z.raw_eps_to_std(P.EPS_RAW)
        sa, ca = P.pgd_attack(models["M1"][0], s_te[risk_te], c_te[risk_te],
                              y_te[risk_te], es, ceps, mode="risk2normal", steps=15)
        # recover approximate raw perturbations from standardised delta
        raw_adv = {k: raw_te[k][risk_te].copy() for k in raw_te}
        for j, f in enumerate(FEATS_M1):
            if f in raw_adv:
                raw_adv[f] = raw_adv[f] + (sa[:, j] - s_te[risk_te, j]) * z.sd[FEATS_M1.index(f)]
        valid = checker.valid(raw_adv)
        pred = P.decision(P.predict_probs(models["M1"][0], sa, ca), tau)
        pred_def = np.where(valid, pred, 1)
        phys["evasion"][str(db)] = {
            "attack_quarantine_rate": float((~valid).mean()),
            "asr_no_check": float((pred == 0).mean()),
            "asr_with_check": float((pred_def == 0).mean()),
        }
        print(f"  {db}dB: quarantine={float((~valid).mean()):.3f} "
              f"ASR {float((pred==0).mean()):.3f} -> {float((pred_def==0).mean()):.3f}")
    results["physics_defence"] = phys

    # ---------------- backdoor ----------------
    print("[E5] backdoor poisoning + activation-clustering defence")
    bd = backdoor_experiment(raw, z, FEATS_M1, s, c, y, tr, va, te)
    results["backdoor"] = bd
    print(f"  ASR={bd['backdoor_asr']:.3f} -> {bd['activation_clustering_defence']['backdoor_asr']:.3f}; "
          f"clean F1={bd['clean']['f1_macro']:.4f} -> {bd['activation_clustering_defence']['clean']['f1_macro']:.4f}; "
          f"poison recall={bd['activation_clustering_defence']['poison_recall']:.3f}")

    # ---------------- artifact security ----------------
    print("[E6] artifact / deserialisation security")
    art = artifact_experiment(os.path.join(MODELS, "_artifact_demo"))
    results["artifact"] = art
    print(" ", art)

    # ---------------- NaN fail-open ----------------
    print("[E7] NaN fail-open test")
    nan = nan_experiment(models["M1"][0], z, tau, s, c, y, raw, te)
    results["nonfinite"] = nan
    print(" ", nan)

    results["runtime_s"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(jdump(results), f, ensure_ascii=False, indent=2)
    print(f"[done] {OUT}  ({results['runtime_s']}s)")


if __name__ == "__main__":
    main()
