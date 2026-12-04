"""Approach 2 (Bahram, 5 Dec): direct multidimensional composite membership, SIMULATED joint traffic vectors x=(G_PO,G_PT,G_FT,dv).
Truth: heterogeneous multi-peak composite concept 'lane change' (3 modes with different sharpness / anisotropy) vs a broad 'lane keeping' concept; labels ~ Bernoulli(S_true)."""
import sys, pickle, numpy as np, pandas as pd, time; sys.path.insert(0, '/home/claude/gmp_exp')
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from mdexp.run_md import build, metrics, best_tau, predict, latency
from mdexp.data import Norm
def truth(X):
    def mode(a, c, b, p): c, b, p = map(np.array, (c, b, p)); return a*np.exp(-(np.abs((X-c)/b)**p).sum(1))
    muLC = mode(.9, [.2, .3, .3, .8], [.25, .35, .35, .25], [6, 1, 1, 2])+mode(.7, [.8, .7, .6, .3], [.3, .3, .3, .2], [2, 2, 2, 2])+mode(.8, [.5, .15, .8, .5], [.12, .2, .25, .12], [1, 4, 2, 1])
    muLK = .12+.45*np.exp(-(((X-.5)/.7)**2).sum(1)); muLC = np.minimum(muLC, 1.0)
    return muLC/(muLC+muLK)
MODELS = ['Tri-FIS', 'Gau-FIS', 'Bsp-FIS', 'MD-Gau', 'MD-Bsp', 'MD-Bsp-NL', 'Sparse MD-Bsp', 'MD-GMP', 'MD-GMP(K=1)', 'Logistic']
def one(seed, N=6000):
    rng = np.random.default_rng(500+seed); X = rng.uniform(0, 1, (N, 4)); S = truth(X); y = (rng.uniform(size=N) < S).astype(int)
    i = rng.permutation(N); tr, va, te = i[:int(.6*N)], i[int(.6*N):int(.8*N)], i[int(.8*N):]
    out = []
    r0 = dict(seed=seed, model='ORACLE (true S)', params=0, rules=0, train_s=0, **{'in_'+k: v for k, v in metrics(y[te], S[te], best_tau(y[va], S[va])).items()}, rmse_S=0.0); out.append(r0)
    for name in MODELS:
        t0 = time.time()
        if name == 'Logistic': lr = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]); f = lambda Z: lr.predict_proba(Z)[:, 1]; npar, rules, tt = 5, 0, time.time()-t0; extra = {}
        else: m, tt, extra = build(name, X[tr], y[tr], X[va], y[va], seed); f = lambda Z, m=m: predict(m, Z); npar, rules = m.paper_nparams(), getattr(m, 'rules', 0)
        Pt = f(X[te]); r = dict(seed=seed, model=name, params=npar, rules=rules, train_s=tt, **extra, **{'in_'+k: v for k, v in metrics(y[te], Pt, best_tau(y[va], f(X[va]))).items()}, rmse_S=float(np.sqrt(np.mean((Pt-S[te])**2)))); out.append(r)
    return out
if __name__ == '__main__':
    NS = int(sys.argv[2]); jobs = int(sys.argv[3]); R = []
    with Pool(jobs) as p:
        for i, r in enumerate(p.imap_unordered(one, range(NS))): R += r; print('seed batch', i+1, flush=True)
    D = pd.DataFrame(R); D.to_csv(f'{sys.argv[1]}.csv', index=False)
    g = D.groupby('model').agg(params=('params', 'mean'), PRAUC=('in_PRAUC', 'mean'), PR_sd=('in_PRAUC', 'std'), ROCAUC=('in_ROCAUC', 'mean'), Brier=('in_Brier', 'mean'), RMSE_S=('rmse_S', 'mean'), RMSE_sd=('rmse_S', 'std'), prev=('in_prev', 'mean')).round(4)
    print(g.sort_values('RMSE_S').to_string()); print('DONE')
