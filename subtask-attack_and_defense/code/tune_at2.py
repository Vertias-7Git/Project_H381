import os, sys, json, copy
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perception as P

d = P.load_npz("../data/deepmimo_3class.npz")
tr = d["split"] == 0; va = d["split"] == 1; te = d["split"] == 2
feats = ["rssi", "rsrp", "path_loss", "delay_spread", "doppler", "snr", "sinr"]
s, c, y = P.build_xy(d, feats)
z = P.Standardizer(feats).fit(s[tr], c[tr]); s, c = z.transform(s, c)
ck = torch.load("../models/M1.pt", weights_only=False)
base = P.EnvNet(s.shape[1]); base.load_state_dict(ck["state"]); base.eval()
ceps = z.csi_eps_to_std()

def setb(db):
    for k in ["rssi","rsrp","path_loss","snr","sinr"]: P.EPS_RAW[k] = db

def curve(model, tau):
    out={}; risk=y!=0
    for db in [2,5,10,20]:
        setb(db); es=z.raw_eps_to_std(P.EPS_RAW)
        sa,ca=P.pgd_attack(model,s[risk],c[risk],y[risk],es,ceps,mode="risk2normal",steps=15)
        out[db]=float((P.decision(P.predict_probs(model,sa,ca),tau)==0).mean())
    return out

def at_train(eps_db=5.0, steps=3, epochs=50, mix_clean=0.5, seed=2026):
    setb(eps_db); es = z.raw_eps_to_std(P.EPS_RAW); ec = ceps
    P.set_seed(seed)
    model = P.EnvNet(s.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    s_t=torch.tensor(s[tr]); c_t=torch.tensor(c[tr]); y_t=torch.tensor(y[tr])
    sv=torch.tensor(s[va]); cv=torch.tensor(c[va]); yv=torch.tensor(y[va])
    n=len(y_t); best=-1; best_state=None
    eps_s=torch.tensor(es).view(1,-1); eps_c=float(ec)
    for ep in range(epochs):
        model.train(); perm=torch.randperm(n)
        for i in range(0,n,128):
            b=perm[i:i+128]
            x0=s_t[b]; c0=c_t[b]; yy=y_t[b]
            # random-start PGD (untargeted)
            delta=(torch.rand_like(x0)*2-1)*eps_s
            dc=(torch.rand_like(c0)*2-1)*eps_c
            xa=(x0+delta).detach(); ca=(c0+dc).detach()
            for _ in range(steps):
                xa.requires_grad_(True); ca.requires_grad_(True)
                loss=F.cross_entropy(model(xa,ca),yy)
                gs,gc=torch.autograd.grad(loss,[xa,ca])
                xa=(xa+(eps_s/(steps*0.7))*gs.sign()).clamp(x0-eps_s,x0+eps_s).detach()
                ca=(ca+(eps_c/(steps*0.7))*gc.sign()).clamp(c0-eps_c,c0+eps_c).detach()
            logits=model(xa,ca)
            loss=F.cross_entropy(logits,yy)
            if mix_clean>0:
                loss=(1-mix_clean)*loss + mix_clean*F.cross_entropy(model(x0,c0),yy)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): pv=model(sv,cv).argmax(1).numpy()
        from sklearn.metrics import f1_score
        f1=f1_score(y[va],pv,average='macro')
        if f1>best: best=f1; best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); model.eval()
    return model

for eps_db, steps in [(5,3),(10,3),(5,7)]:
    model=at_train(eps_db=eps_db,steps=steps,epochs=50)
    T=P.calibrate_temperature(model,s[va],c[va],y[va]); tau,_=P.pick_threshold(P.predict_probs(model,s[va],c[va]),y[va])
    m=P.compute_metrics(y[te],P.decision(P.predict_probs(model,s[te],c[te]),tau))
    print(f"PGD-AT eps={eps_db} steps={steps} tau={tau:.2f} clean F1={m['f1_macro']:.4f} det={m['detection_rate']:.3f} FAR={m['false_alarm_rate']:.3f} curve={curve(model,tau)}")
