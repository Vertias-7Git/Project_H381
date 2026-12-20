import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

d = P.load_npz("../data/deepmimo_3class.npz")
tr = d["split"] == 0; va = d["split"] == 1; te = d["split"] == 2
feats = ["rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr"]
s, c, y = P.build_xy(d, feats)
z = P.Standardizer(feats).fit(s[tr], c[tr]); s, c = z.transform(s, c)
base, _, _, tau0 = None, None, None, None
ck = torch.load("../models/M1.pt", weights_only=False)
base = P.EnvNet(s.shape[1]); base.load_state_dict(ck["state"]); base.eval()
ceps = z.csi_eps_to_std()

def setb(db):
    for k in ["rssi","rsrp","path_loss","snr","sinr"]: P.EPS_RAW[k] = db

def evalm(model, tau):
    return P.compute_metrics(y[te], P.decision(P.predict_probs(model, s[te], c[te]), tau))

def curve(model, tau, budgets=(5,10,20)):
    out={}
    risk=y!=0
    for db in budgets:
        setb(db); es=z.raw_eps_to_std(P.EPS_RAW)
        sa,ca=P.pgd_attack(model,s[risk],c[risk],y[risk],es,ceps,mode="risk2normal",steps=15)
        out[db]=float((P.decision(P.predict_probs(model,sa,ca),tau)==0).mean())
    return out

for name, db_at, directions, ratio in [
    ("A_risk_only_10", 10, "risk", 1),
    ("B_risk_only_5", 5, "risk", 1),
    ("C_both_10_2to1", 10, "both", 2),
    ("D_risk_only_20", 20, "risk", 1),
]:
    setb(db_at); es=z.raw_eps_to_std(P.EPS_RAW)
    risk=tr&(y!=0); normal=tr&(y==0)
    s_adv=s.copy(); c_adv=c.copy()
    sa,ca=P.pgd_attack(base,s[risk],c[risk],y[risk],es,ceps,mode="risk2normal",steps=10)
    s_adv[risk],c_adv[risk]=sa,ca
    if directions=="both":
        sa,ca=P.pgd_attack(base,s[normal],c[normal],y[normal],es,ceps,mode="normal2risk",steps=10)
        s_adv[normal],c_adv[normal]=sa,ca
    reps = ratio
    s2=np.concatenate([s[tr]]+[s_adv[tr]]*reps,0)
    c2=np.concatenate([c[tr]]+[c_adv[tr]]*reps,0)
    y2=np.concatenate([y[tr]]+[y[tr]]*reps,0)
    model,vf1=P.train_model(s2,c2,y2,s[va],c[va],y[va],epochs=80,focal=True,seed=2026)
    T=P.calibrate_temperature(model,s[va],c[va],y[va])
    tau,_=P.pick_threshold(P.predict_probs(model,s[va],c[va]),y[va])
    m=evalm(model,tau); cv=curve(model,tau)
    print(name, "vf1",round(vf1,4),"tau",round(tau,2),"clean",round(m['f1_macro'],4),
          round(m['detection_rate'],3),round(m['false_alarm_rate'],3),"curve",cv)
PY