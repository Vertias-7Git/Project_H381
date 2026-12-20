import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

DATA = "../data/deepmimo_3class.npz"
d = P.load_npz(DATA)
tr = d["split"] == 0; va = d["split"] == 1; te = d["split"] == 2
print("splits", tr.sum(), va.sum(), te.sum())

for tag, feats in [("M0", ["rssi", "path_loss", "delay_spread", "doppler", "snr", "rsrp"]),
                   ("M1", ["rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr"])]:
    t0 = time.time()
    s, c, y = P.build_xy(d, feats)
    z = P.Standardizer(feats).fit(s[tr], c[tr])
    s, c = z.transform(s, c)
    model, vf1 = P.train_model(s[tr], c[tr], y[tr], s[va], c[va], y[va], epochs=60, verbose=False)
    T = P.calibrate_temperature(model, s[va], c[va], y[va])
    pv = P.predict_probs(model, s[va], c[va])
    tau, _ = P.pick_threshold(pv, y[va])
    pt = P.predict_probs(model, s[te], c[te])
    m = P.compute_metrics(y[te], P.decision(pt, tau))
    print(tag, "T", T, "tau", round(tau, 2), "time", round(time.time()-t0, 1))
    print(json.dumps({k: m[k] for k in ["accuracy", "f1_macro", "detection_rate", "false_alarm_rate"]}, indent=1))
    print(m["per_class_recall"], m["per_class_f1"])
    print("cm", m["confusion_matrix"])
    torch.save({"state": model.state_dict(), "std": z.state(), "T": T, "tau": tau, "feats": feats}, f"../models/{tag}.pt")
