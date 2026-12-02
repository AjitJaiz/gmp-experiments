"""Run the Section-V (GMP_FM_24) lane-change experiments. usage: python -m mdexp.run_md --dev data_ngsim2.csv --ext data_highd.csv --seeds 20 --out res_md_ngsim"""
import argparse, os, pickle, time, numpy as np, pandas as pd, torch
from multiprocessing import Pool
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from .data import load, split, Norm, FEATS
from .models import MDGMP, MDBsp, FIS, fit
STEPS = 500
def predict(m, X):
    with torch.no_grad(): return m(torch.tensor(X, dtype=torch.float32)).numpy()
def best_tau(y, S):
    pr, rc, th = precision_recall_curve(y, S); f = 2*pr*rc/np.maximum(pr+rc, 1e-12); i = int(np.nanargmax(f[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5
def metrics(y, S, tau):
    yh = (S >= tau).astype(int); tp = ((yh == 1) & (y == 1)).sum(); fp = ((yh == 1) & (y == 0)).sum(); fn = ((yh == 0) & (y == 1)).sum(); tn = ((yh == 0) & (y == 0)).sum()
    pr = tp/max(tp+fp, 1); rc = tp/max(tp+fn, 1); f1 = 2*pr*rc/max(pr+rc, 1e-12)
    return dict(Acc=(tp+tn)/len(y), Prec=pr, Rec=rc, F1=f1, BAcc=(rc+tn/max(tn+fp, 1))/2, PRAUC=average_precision_score(y, S), ROCAUC=roc_auc_score(y, S), Brier=brier_score_loss(y, np.clip(S, 0, 1)), prev=float(y.mean()), tau=tau)
def latency(m, n=1, reps=1500):
    x = torch.rand(n, 4); ts = []
    with torch.no_grad():
        for _ in range(50): m(x)
        for _ in range(reps): t = time.perf_counter(); m(x); ts.append((time.perf_counter()-t)*1e6)
    return float(np.median(ts)), float(np.percentile(ts, 95))
def build(name, Xt, yt, Xv, yv, seed):
    """returns (model, train_seconds, extra). Identical optimisation budget (STEPS Adam steps per start) for every model."""
    t0 = time.time(); prior = float(yt.mean()); extra = {}
    if name in ('MD-GMP', 'MD-Gau', 'MD-GMP(K=1)', 'MD-GMP(g=1)', 'MD-GMP(K=2)'):
        Ks = {'MD-GMP': (1, 2, 3), 'MD-Gau': (1, 2, 3), 'MD-GMP(K=1)': (1,), 'MD-GMP(g=1)': (2,), 'MD-GMP(K=2)': (2,)}[name]; best = None
        for K in Ks:
            for st in range(3):
                m = MDGMP(K, Xt, yt, seed*10+st, fix_p=2 if name == 'MD-Gau' else None, fix_g=1 if name == 'MD-GMP(g=1)' else None)
                vl = fit(m, Xt, yt, Xv, yv, steps=STEPS)
                if best is None or vl < best[0]: best = (vl, m, K)
        m = best[1]; extra['K'] = best[2]
    elif name == 'MD-Bsp': m = MDBsp(5); fit(m, Xt, yt, Xv, yv, steps=STEPS)
    elif name == 'MD-Bsp-NL': m = MDBsp(5, nl=True); fit(m, Xt, yt, Xv, yv, steps=STEPS)
    elif name == 'Sparse MD-Bsp': m = MDBsp(5, rank=2); fit(m, Xt, yt, Xv, yv, steps=STEPS)
    elif name in ('Tri-FIS', 'Gau-FIS', 'Bsp-FIS'): m = FIS({'Tri-FIS': 'tri', 'Gau-FIS': 'gau', 'Bsp-FIS': 'bsp'}[name], Xt, prior=prior); fit(m, Xt, yt, Xv, yv, steps=STEPS)
    elif name == 'Sparse-FIS': m = FIS('gau', Xt, sparse=16, prior=prior); fit(m, Xt, yt, Xv, yv, steps=STEPS)
    return m, time.time()-t0, extra
MODELS = ['Tri-FIS', 'Gau-FIS', 'Bsp-FIS', 'Sparse-FIS', 'MD-Gau', 'MD-Bsp', 'MD-Bsp-NL', 'Sparse MD-Bsp', 'MD-GMP', 'MD-GMP(K=1)', 'MD-GMP(g=1)', 'Logistic']
def run_seed(a):
    seed, dev, ext, H = a; rec = []; dd = dev if isinstance(dev, pd.DataFrame) else None
    s = split(dev, seed); nm = Norm().fit(s['train'][FEATS].values)
    X = {k: nm(v[FEATS].values) for k, v in s.items()}; y = {k: v.label.values for k, v in s.items()}
    Xe = nm(ext[FEATS].values) if ext is not None else None; ye = ext.label.values if ext is not None else None
    for name in MODELS:
        if name == 'Logistic':
            t0 = time.time(); lr = LogisticRegression(C=1.0, max_iter=1000).fit(X['train'], y['train']); tt = time.time()-t0
            f = lambda Z: lr.predict_proba(Z)[:, 1]; npar, rules, lat, extra = 5, 0, (np.nan, np.nan), {}
            import timeit; xx = np.random.rand(1, 4); L = [timeit.timeit(lambda: lr.predict_proba(xx), number=1)*1e6 for _ in range(300)]; lat = (float(np.median(L)), float(np.percentile(L, 95)))
        else:
            m, tt, extra = build(name, X['train'], y['train'], X['val'], y['val'], seed); f = lambda Z, m=m: predict(m, Z)
            npar, rules, lat = m.paper_nparams(), (m.rules if hasattr(m, 'rules') else 0), latency(m)
        tau = best_tau(y['val'], f(X['val'])); r = dict(seed=seed, H=H, model=name, params=npar, rules=rules, train_s=tt, lat_med_us=lat[0], lat_p95_us=lat[1], storage_B=4*npar, **extra)
        S = f(X['test']); r.update({'in_'+k: v for k, v in metrics(y['test'], S, tau).items()}); r['S_test'] = S.astype(np.float32); r['y_test'] = y['test']
        if Xe is not None: r.update({'ext_'+k: v for k, v in metrics(ye, f(Xe), tau).items()})
        rec.append(r)
    return rec
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dev'); ap.add_argument('--ext', default='none'); ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--H', type=float, nargs='+', default=[2.0]); ap.add_argument('--jobs', type=int, default=2); ap.add_argument('--out'); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); allrec = []
    for H in a.H:
        dev = load(a.dev, H); ext = load(a.ext, H) if a.ext != 'none' else None
        print(f'H={H}s dev rows {len(dev)} vehicles {dev.vehicle_id.nunique()} prevalence {dev.label.mean():.3f}' + (f' | ext rows {len(ext)} prev {ext.label.mean():.3f}' if ext is not None else ''), flush=True)
        with Pool(a.jobs) as p:
            for i, rec in enumerate(p.imap_unordered(run_seed, [(s, dev, ext, H) for s in range(a.seeds)])): allrec += rec; print(f'  H={H} seed batch {i+1}/{a.seeds} done', flush=True)
        pickle.dump(allrec, open(f'{a.out}/raw_md.pkl', 'wb'))
    print('DONE')
