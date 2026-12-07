"""REAL data (NGSIM US-101): empirical 'strong speed adjustment' curve A(dv), dv = v_leader - v_ego, strong = |ego speed change in next 2 s| >= 2 m/s.
Curve fitted on a random half of the VEHICLES, scored on the other half (weighted RMSE over bins with >=30 samples). 30 random splits."""
import numpy as np, pandas as pd, sys, pickle
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear, least_squares
THR = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].replace('.','').isdigit() else 2.0; SUF = '' if THR == 2.0 else f'_thr{THR:g}'
E = pd.read_csv('real/us101_events.csv'); E['strong'] = (E.dvn.abs() >= THR).astype(float)
LO, HI, W = -8.0, 8.0, 0.5; edges = np.arange(LO, HI+1e-9, W); ctr = (edges[:-1]+edges[1:])/2; U = (ctr-LO)/(HI-LO)*10
E = E[(E.dv > LO) & (E.dv < HI)].copy(); E['bin'] = np.clip(((E.dv-LO)//W).astype(int), 0, len(ctr)-1)
def curve(d): g = d.groupby('bin').strong.agg(['mean', 'count']).reindex(range(len(ctr))); return g['mean'].values, g['count'].fillna(0).values
def bsd(x, M, q=3):
    ni = M-q-1; kn = np.r_[[0]*(q+1), np.linspace(0, 10, ni+2)[1:-1], [10]*(q+1)]; return BSpline.design_matrix(np.clip(x, 0, 10-1e-12), kn, q).toarray()
def gmp(u, th, K):
    z = 0
    for i in range(K): a, c, b, p = th[4*i:4*i+4]; z = z+a*np.exp(-np.abs((u-c)/b)**p)
    zg = np.power(np.maximum(z, 1e-300), th[-1]); return zg/(1+zg)
def gm(u, th, K): return np.minimum(1, sum(th[3*i]*np.exp(-((u-th[3*i+1])/th[3*i+2])**2) for i in range(K)))
def tri(u, th, K): return np.max([th[3*i]*np.clip(1-np.abs(u-th[3*i+1])/th[3*i+2], 0, 1) for i in range(K)], 0)
def ms(fun, x, y, w, K, rng, lb1, ub1, init, tail=None, n_init=8):
    lb = np.tile(lb1, K); ub = np.tile(ub1, K)
    if tail: lb = np.r_[lb, tail[0]]; ub = np.r_[ub, tail[1]]
    best = None
    for _ in range(n_init):
        th0 = np.concatenate([init(rng) for _ in range(K)])
        if tail: th0 = np.r_[th0, rng.uniform(.5, 2)]
        th0 = np.clip(th0, lb+1e-9, ub-1e-9)
        try: r = least_squares(lambda th: w*(fun(x, th, K)-y), th0, bounds=(lb, ub), max_nfev=400)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    return lambda u: fun(u, best.x, K), best.x
init4 = lambda r: [r.uniform(.2, .7), r.uniform(0, 10), r.uniform(.3, 2), r.uniform(1, 5)]; init3 = lambda r: [r.uniform(.2, .7), r.uniform(0, 10), r.uniform(.3, 2)]
FAM = {'B-spline': ([5, 9, 13, 17, 21], lambda M: M), 'GMPFM': ([1, 2, 3, 4], lambda K: 4*K+1), 'Gaussian mixture': ([1, 2, 3, 4, 5, 6], lambda K: 3*K), 'Triangular combination': ([1, 2, 3, 4, 5, 6], lambda K: 3*K)}
vehs = E.veh.unique(); rows = []; full = {}
for rep in range(30):
    rng = np.random.default_rng(rep); p = rng.permutation(vehs); A = set(p[:len(p)//2]); ya, na = curve(E[E.veh.isin(A)]); yb, nb = curve(E[~E.veh.isin(A)])
    oka = na >= 30; okb = nb >= 30; wa = np.sqrt(np.minimum(na, 3000))[oka]; wa = wa/wa.mean(); wb = nb[okb]/nb[okb].sum()
    for fam, (Ks, npar) in FAM.items():
        for K in Ks:
            if fam == 'B-spline': Bm = bsd(U[oka], K)*wa[:, None]; a = lsq_linear(Bm, ya[oka]*wa, bounds=(0, 1)).x; f = lambda u, a=a, K=K: bsd(u, K)@a; th = a
            elif fam == 'GMPFM': f, th = ms(gmp, U[oka], ya[oka], wa, K, rng, [1e-5, 0, .05, 1], [20, 10, 10, 12], init4, tail=([.1], [10]))
            elif fam == 'Gaussian mixture': f, th = ms(gm, U[oka], ya[oka], wa, K, rng, [1e-5, 0, .05], [1.5, 10, 10], init3)
            else: f, th = ms(tri, U[oka], ya[oka], wa, K, rng, [1e-5, 0, .05], [1, 10, 10], init3)
            tr = np.sqrt(np.average((f(U[oka])-ya[oka])**2, weights=na[oka])); te = np.sqrt(np.sum(wb*(f(U[okb])-yb[okb])**2))
            rows.append(dict(rep=rep, family=fam, K=K, params=npar(K), train_rmse=tr, heldout_rmse=te))
    if rep == 0: yf, nf = curve(E); full = dict(ctr=ctr, y=yf, n=nf)
D = pd.DataFrame(rows); D.to_csv(f'real/fit_real_results{SUF}.csv', index=False)
T = D.groupby(['family', 'params']).agg(heldout=('heldout_rmse', 'mean'), sd=('heldout_rmse', 'std'), train=('train_rmse', 'mean')).round(4).reset_index(); T.to_csv(f'real/fit_real_table{SUF}.csv', index=False)
pd.set_option('display.width', 200); print(T.pivot(index='params', columns='family', values='heldout').to_string())
pickle.dump(full, open(f'real/full_curve{SUF}.pkl', 'wb'))
