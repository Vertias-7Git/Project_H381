# -*- coding: utf-8 -*-
"""Exploration: derived physical features + seed ensemble for M2."""
import numpy as np, torch, sys, json
sys.path.insert(0, '.')
import perception as P

d = P.load_npz('../data/deepmimo_3class.npz')
tr = d['split'] == 0; va = d['split'] == 1; te = d['split'] == 2

def csi_stats(re, im):
    z = re + 1j * im
    p = np.abs(z) ** 2
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    pmax = p.max(1)
    papr = pmax / np.maximum(p.mean(1), 1e-12)
    peak = p.argmax(1).astype(np.float64)
    nz = (p > 0.05).sum(1).astype(np.float64)
    # RMS delay spread of tap power
    idx = np.arange(p.shape[1])[None, :]
    mt = (p * idx).sum(1)
    ds = np.sqrt(np.maximum((p * (idx - mt[:, None]) ** 2).sum(1), 0.0))
    first = p[:, 0]
    # spectral flatness of frequency response
    H = np.fft.fft(z, axis=1)
    ph = np.abs(H) ** 2 + 1e-12
    sf = np.exp(np.mean(np.log(ph), 1)) / np.mean(ph, 1)
    # phase circular variance
    ang = np.angle(z)
    cv = 1 - np.abs(np.mean(np.exp(1j * ang), 1))
    return np.stack([papr, peak, nz, ds, first, sf, cv], 1).astype(np.float32)

base = ["rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr"]
der = np.stack([
    d['rssi'] - d['rsrp'],
    d['sinr'] - d['snr'],
    d['snr'] + d['path_loss'],
    d['rsrp'] + d['path_loss'],
    np.log1p(d['delay_spread']),
], 1).astype(np.float32)
cst = csi_stats(d['csi_re'], d['csi_im'])
X = np.concatenate([np.stack([d[f] for f in base], 1), der, cst], 1).astype(np.float32)
names = base + ['rssi_rsrp', 'sinr_snr', 'snr_pl', 'rsrp_pl', 'log_ds'] + \
        ['csi_papr', 'csi_peak', 'csi_nz', 'csi_ds', 'csi_first', 'csi_flat', 'csi_phasecv']
y = d['label'].astype(np.int64)
csi = np.stack([d['csi_re'], d['csi_im']], 1).astype(np.float32)

# alternative feature subsets
SETS = {
  'M1': base,
  'M2a': base + ['rssi_rsrp', 'sinr_snr'],
  'M2b': base + ['rssi_rsrp', 'sinr_snr', 'snr_pl', 'rsrp_pl', 'log_ds'],
  'M2c': names,
}

def fit_eval(feats, seeds=(7, 17, 27, 37, 47), epochs=80):
    idx = [names.index(f) for f in feats]
    xs = X[:, idx]
    z = P.Standardizer(feats).fit(xs[tr], csi[tr])
    s, c = z.transform(xs, csi)
    probs = []
    for sd in seeds:
        m, vf = P.train_model(s[tr], c[tr], y[tr], s[va], c[va], y[va], epochs=epochs, seed=sd, verbose=False)
        probs.append(P.predict_probs(m, s[va], c[va]))
    ens = np.mean(probs, 0)
    # threshold selection rules
    out = {}
    for lim in [0.10, 0.05, 0.03]:
        for obj in ['f1', 'det']:
            best = None
            for tau in np.arange(0.05, 0.96, 0.01):
                met = P.compute_metrics(y[va], P.decision(ens, tau))
                if met['false_alarm_rate'] > lim: continue
                key = met['f1_macro'] if obj == 'f1' else met['detection_rate']
                if best is None or key > best[0]: best = (key, tau)
            if best:
                tau = best[1]
                # retrain-free test impossible with local models; recompute later
                out[f'lim{lim}_{obj}'] = round(tau, 2)
    return z, s, c, probs, ens, out

# Train each set once, store models/probs
import pickle
res = {}
for key, feats in SETS.items():
    print('==', key, len(feats))
    idx = [names.index(f) for f in feats]
    xs = X[:, idx]
    z = P.Standardizer(feats).fit(xs[tr], csi[tr])
    s, c = z.transform(xs, csi)
    models = []
    pv, pt = [], []
    for sd in (7, 17, 27, 37, 47):
        m, vf = P.train_model(s[tr], c[tr], y[tr], s[va], c[va], y[va], epochs=80, seed=sd, verbose=False)
        models.append(m)
        pv.append(P.predict_probs(m, s[va], c[va]))
        pt.append(P.predict_probs(m, s[te], c[te]))
    for tag, probs in [('single7', [pv[0]]), ('ens5', pv)]:
        e = np.mean(probs, 0)
        mets = {}
        for lim in [0.10, 0.05, 0.03]:
            for obj in ['f1', 'det']:
                best = None
                for tau in np.arange(0.05, 0.96, 0.01):
                    met = P.compute_metrics(y[va], P.decision(e, tau))
                    if met['false_alarm_rate'] > lim: continue
                    key = met['f1_macro'] if obj == 'f1' else met['detection_rate']
                    if best is None or key > best[0]: best = (key, tau)
                tau = best[1]
                mt = P.compute_metrics(y[te], P.decision(np.mean(pt, 0), tau))
                mets[f'{lim}_{obj}'] = dict(tau=round(tau,2), f1=round(mt['f1_macro'],4),
                    det=round(mt['detection_rate'],3), far=round(mt['false_alarm_rate'],3),
                    rec={k:round(v,3) for k,v in mt['per_class_recall'].items()})
        res[f'{key}_{tag}'] = mets
        print(key, tag, json.dumps(mets, ensure_ascii=False))
with open('../results/m2_explore.json','w') as f: json.dump(res,f,ensure_ascii=False,indent=2)
