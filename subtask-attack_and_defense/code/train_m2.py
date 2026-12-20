# -*- coding: utf-8 -*-
"""Train the optimised M2 model (derived features + 5-seed ensemble)."""

import os, json, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '.')
import perception as P
import feature_engineering as FE

DATA = '../data/deepmimo_3class.npz'
OUT = '../models/M2.pt'
SEEDS = (7, 17, 27, 37, 47)
EPOCHS = 80


def ensemble_logits(states, s, c, chunk=1024):
    out = []
    for st in states:
        m = P.EnvNet(s.shape[1])
        m.load_state_dict(st)
        m.eval()
        logits = []
        with torch.no_grad():
            for i in range(0, len(s), chunk):
                logits.append(m(torch.tensor(s[i:i + chunk]),
                                torch.tensor(c[i:i + chunk])))
        out.append(torch.cat(logits, 0))
    return torch.stack(out, 0).mean(0)


def pick_threshold_from_probs(probs, y, max_far=0.05, objective='f1'):
    best_tau, best = 0.5, -1.0
    for tau in np.arange(0.05, 0.96, 0.01):
        met = P.compute_metrics(y, P.decision(probs, tau))
        if met['false_alarm_rate'] > max_far:
            continue
        key = met['f1_macro'] if objective == 'f1' else met['detection_rate']
        if key > best:
            best, best_tau = key, float(tau)
    return best_tau


def ece(probs, y, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def main():
    d = P.load_npz(DATA)
    tr, va, te = d['split'] == 0, d['split'] == 1, d['split'] == 2
    y = d['label'].astype(np.int64)
    X = FE.build_matrix(d, FE.M2)
    csi = FE.csi_tensor(d)
    z = P.Standardizer(FE.M2).fit(X[tr], csi[tr])
    s, c = z.transform(X, csi)

    states, pv, pt = [], [], []
    for sd in SEEDS:
        m, vf = P.train_model(s[tr], c[tr], y[tr], s[va], c[va], y[va],
                              epochs=EPOCHS, seed=sd, verbose=False)
        states.append({k: v.detach().clone() for k, v in m.state_dict().items()})
        pv.append(P.predict_probs(m, s[va], c[va]))
        pt.append(P.predict_probs(m, s[te], c[te]))
        print(f'seed {sd}: val_f1={vf:.4f}')

    # temperature calibration of the mean ensemble logits
    lv = ensemble_logits(states, s[va], c[va])
    yv = torch.tensor(y[va], dtype=torch.long)
    best_T, best_nll = 1.0, float('inf')
    for T in np.arange(0.5, 4.01, 0.05):
        nll = float(F.cross_entropy(lv / T, yv))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    pv_e = F.softmax(lv / best_T, 1).numpy()
    lt = ensemble_logits(states, s[te], c[te])
    pt_e = F.softmax(lt / best_T, 1).numpy()

    tau = pick_threshold_from_probs(pv_e, y[va], max_far=0.05, objective='f1')
    met = P.compute_metrics(y[te], P.decision(pt_e, tau))
    met['temperature'] = best_T
    met['threshold'] = tau
    met['ece'] = ece(pt_e, y[te])

    # operating points for sensitivity analysis
    ops = {}
    for lim in (0.10, 0.05, 0.03):
        for obj in ('f1', 'det'):
            t = pick_threshold_from_probs(pv_e, y[va], lim, obj)
            mm = P.compute_metrics(y[te], P.decision(pt_e, t))
            ops[f'{lim}_{obj}'] = {'tau': t, 'f1_macro': mm['f1_macro'],
                                   'detection_rate': mm['detection_rate'],
                                   'false_alarm_rate': mm['false_alarm_rate']}

    per_seed = []
    for i, sd in enumerate(SEEDS):
        m = P.compute_metrics(y[te], P.decision(pt[i], tau))
        per_seed.append({'seed': sd, 'f1_macro': m['f1_macro'],
                         'detection_rate': m['detection_rate'],
                         'false_alarm_rate': m['false_alarm_rate']})

    out = {'feats': FE.M2, 'seeds': list(SEEDS), 'temperature': best_T,
           'threshold': tau, 'test': met, 'operating_points': ops,
           'per_seed': per_seed,
           'ensemble_val_f1': max(x['f1_macro'] for x in
                                  [P.compute_metrics(y[va], P.decision(pv_e, tau))])}
    torch.save({'states': states, 'std': z.state(), 'T': best_T, 'tau': tau,
                'feats': FE.M2, 'seeds': list(SEEDS)}, OUT)
    with open('../results/m2_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in met.items() if k != 'confusion_matrix'},
                     ensure_ascii=False, indent=2))
    print('threshold', tau, 'T', best_T, 'ece', round(met['ece'], 4))
    print('ops', json.dumps(ops, ensure_ascii=False))
    print('saved', OUT)


if __name__ == '__main__':
    main()
