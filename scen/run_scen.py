"""Prototype: multi-peak 'need for speed adjustment' A(dv) scenarios (SYNTHETIC ground truth, made-up peaks).
Compare equal-data fits: B-spline, GMPFM, Gaussian mixture (clipped sum), triangular combination (max), single Gaussian/triangle."""
import numpy as np, pandas as pd, sys, os, pickle
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear, least_squares
ONLY = sys.argv[3].split(',') if len(sys.argv) > 3 else None
out = sys.argv[1]; NS = int(sys.argv[2]) if len(sys.argv) > 2 else 20; os.makedirs(out, exist_ok=True)
def pk(u, h, c, wl, wr, p): w = np.where(u < c, wl, wr); return h*np.exp(-(np.abs(u-c)/w)**p)
# u = (dv+30)/6 in [0,10]  (dv in m/s from -30 to +30)
SC = {
 'S0 control: 3 Gaussian peaks': lambda u: np.clip(pk(u, .9, 2, 1, 1, 2)+pk(u, .6, 5, .8, .8, 2)+pk(u, .8, 8, 1.1, 1.1, 2), 0, .98),
 'S1 racing: flat-top brake / hold / sharp accel': lambda u: np.clip(pk(u, .92, 1.4, 1, 1, 6)+pk(u, .6, 5, .8, .8, 1.5)+pk(u, .98, 8, .5, .5, 1), 0, .98),
 'S2 sudden obstacle: brake spike / hold / evasive': lambda u: np.clip(pk(u, .98, 1, .35, .35, 1)+pk(u, .35, 5, 1.6, 1.6, 4)+pk(u, .8, 8.3, .4, .4, 1.5), 0, .98),
 'S3 drone swarm: skewed speed groups': lambda u: np.clip(pk(u, .8, 2, 1.2, .5, 2)+pk(u, .9, 5.2, .4, 1.4, 2)+pk(u, .7, 8.2, .8, .8, 3), 0, .98),
 'L1 undesirable lane change: two separate dangers': lambda u: np.clip(pk(u, .95, 1.2, .5, .5, 1.5)+pk(u, .6, 6.5, 1.5, 1.5, 4)+pk(u, .8, 9.3, .35, .35, 1), 0, .98),
 'L2 neutral lane change: flat plateau + narrow shoulder': lambda u: np.clip(pk(u, .85, 4.2, 1.1, 1.1, 8)+pk(u, .5, 7.5, .5, .5, 2)+pk(u, .3, 1, .8, .8, 2), 0, .98),
 'L3 desirable lane change: sharp optimum + broad benefit': lambda u: np.clip(pk(u, .98, 3, .3, .3, 1)+pk(u, .55, 7, 1.8, 1.8, 2)+pk(u, .8, 9.4, .5, .5, 3), 0, .98)}
ug = np.linspace(0, 10, 2001)
def bs_design(x, M, q=3):
    ni = M-q-1; kn = np.r_[[0]*(q+1), np.linspace(0, 10, ni+2)[1:-1], [10]*(q+1)]
    return BSpline.design_matrix(np.clip(x, 0, 10-1e-12), kn, q).toarray()
def f_bsp(x, y, M): a = lsq_linear(bs_design(x, M), y, bounds=(0, 1)).x; return lambda u: bs_design(u, M)@a
def gmp(u, th, K):
    z = 0
    for i in range(K): a, c, b, p = th[4*i:4*i+4]; z = z+a*np.exp(-np.abs((u-c)/b)**p)
    zg = np.power(np.maximum(z, 1e-300), th[-1]); return zg/(1+zg)
def gm(u, th, K): return np.minimum(1, sum(th[3*i]*np.exp(-((u-th[3*i+1])/th[3*i+2])**2) for i in range(K)))
def tri(u, th, K): return np.max([th[3*i]*np.clip(1-np.abs(u-th[3*i+1])/th[3*i+2], 0, 1) for i in range(K)], 0)
def ms(fun, x, y, K, rng, npp, lb1, ub1, init, tail=None, n_init=8):
    lb = np.tile(lb1, K); ub = np.tile(ub1, K)
    if tail: lb = np.r_[lb, tail[0]]; ub = np.r_[ub, tail[1]]
    best = None
    for _ in range(n_init):
        th0 = np.concatenate([init(rng) for _ in range(K)]); 
        if tail: th0 = np.r_[th0, rng.uniform(.5, 2)]
        th0 = np.clip(th0, lb+1e-9, ub-1e-9)
        try: r = least_squares(lambda th: fun(x, th, K)-y, th0, bounds=(lb, ub), max_nfev=400)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    return lambda u: fun(u, best.x, K)
init4 = lambda rng: [rng.uniform(.3, 1), rng.uniform(0, 10), rng.uniform(.3, 2), rng.uniform(1, 5)]
init3 = lambda rng: [rng.uniform(.3, 1), rng.uniform(0, 10), rng.uniform(.3, 2)]
FAM = {'B-spline': ([5, 9, 13, 17, 21, 25], lambda M: M), 'GMPFM': ([1, 2, 3, 4, 5], lambda K: 4*K+1), 'Gaussian mixture': ([1, 2, 3, 4, 5, 6], lambda K: 3*K), 'Triangular combination': ([1, 2, 3, 4, 5, 6], lambda K: 3*K)}
rows = []; curves = {}
for sname, ft in SC.items():
    if ONLY and sname[:2] not in ONLY: continue
    truth = ft(ug)
    for seed in range(NS):
        rng = np.random.default_rng(1000+seed); x = rng.uniform(0, 10, 150); y = np.clip(ft(x)+rng.normal(0, .03, 150), 0, 1)
        for fam, (Ks, npar) in FAM.items():
            for K in Ks:
                if fam == 'B-spline': f = f_bsp(x, y, K)
                elif fam == 'GMPFM': f = ms(gmp, x, y, K, rng, 4, [1e-5, 0, .05, 1], [20, 10, 10, 12], init4, tail=([.1], [10]))
                elif fam == 'Gaussian mixture': f = ms(gm, x, y, K, rng, 3, [1e-5, 0, .05], [1.5, 10, 10], init3)
                else: f = ms(tri, x, y, K, rng, 3, [1e-5, 0, .05], [1, 10, 10], init3)
                p = f(ug); rows.append(dict(scenario=sname, seed=seed, family=fam, K=K, params=npar(K), rmse=float(np.sqrt(np.mean((truth-p)**2))), maxerr=float(np.max(np.abs(truth-p)))))
                if seed == 0: curves[(sname, fam, npar(K))] = p
    print(sname, 'done', flush=True)
D = pd.DataFrame(rows); D.to_csv(f'{out}/scenario_fits_all.csv', index=False); pickle.dump(curves, open(f'{out}/curves_seed0.pkl', 'wb'))
tab = D.groupby(['scenario', 'family', 'params']).rmse.agg(['mean', 'std']).reset_index(); tab.to_csv(f'{out}/rmse_by_params.csv', index=False)
need = []
for (s, fam, seed), g in D.groupby(['scenario', 'family', 'seed']):
    ok = g[g.rmse <= .03]; need.append(dict(scenario=s, family=fam, seed=seed, need=int(ok.params.min()) if len(ok) else np.nan))
N = pd.DataFrame(need).groupby(['scenario', 'family']).need.agg(median='median', reached=lambda x: x.notna().mean()).reset_index(); N.to_csv(f'{out}/params_needed_rmse003.csv', index=False)
pd.set_option('display.width', 200)
for s in [k for k in SC if (not ONLY or k[:2] in ONLY)]:
    t = tab[tab.scenario == s]; print('\n', s); print(t.pivot(index='params', columns='family', values='mean').round(4).to_string()); print(N[N.scenario == s].to_string(index=False))
