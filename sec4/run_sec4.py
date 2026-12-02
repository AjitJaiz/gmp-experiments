"""Section IV reproduction (GMP_FM_24): rational bimodal reference, cubic B-spline vs GMPFM."""
import numpy as np, pandas as pd, time, json, sys, os
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear, least_squares
out = sys.argv[1] if len(sys.argv) > 1 else 'sec4_out'; os.makedirs(out, exist_ok=True)
ref = lambda x: 0.85/(1+((x-3)/0.8)**4) + 0.65/(1+((x-7)/1.2)**6)
xf = np.linspace(0, 10, 501); xe = np.linspace(0, 10, 2001); yf = ref(xf); ye = ref(xe)
def design(x, M, q=3):
    n_int = M-q-1; kn = np.r_[[0]*(q+1), np.linspace(0, 10, n_int+2)[1:-1], [10]*(q+1)]
    xx = np.clip(x, 0, 10-1e-12)
    return BSpline.design_matrix(xx, kn, q).toarray(), kn
def fit_bsp(M):
    t = time.perf_counter(); B, _ = design(xf, M); a = lsq_linear(B, yf, bounds=(0, 1)).x
    pred = design(xe, M)[0] @ a; return pred, time.perf_counter()-t
def gmp(x, th, K):
    th = np.asarray(th); z = 0
    for i in range(K):
        a, c, b, p = th[4*i:4*i+4]; z = z + a*np.exp(-np.abs((x-c)/b)**p)
    g = th[-1]; zg = np.power(np.maximum(z, 1e-300), g); return zg/(1+zg)
LB = lambda K: np.r_[np.tile([1e-5, 0, 0.05, 1], K), 0.1]; UB = lambda K: np.r_[np.tile([20, 10, 10, 12], K), 10]
def fit_gmp(K, seed=42, n_init=8):
    rng = np.random.default_rng(seed); t = time.perf_counter(); best = None
    for _ in range(n_init):
        th0 = np.r_[np.concatenate([[rng.uniform(.2, 1.5), rng.uniform(0, 10), rng.uniform(.3, 3), rng.uniform(1, 6)] for _ in range(K)]), rng.uniform(.5, 3)]
        th0 = np.clip(th0, LB(K)+1e-9, UB(K)-1e-9)
        try: r = least_squares(lambda th: gmp(xf, th, K)-yf, th0, bounds=(LB(K), UB(K)), method='trf', max_nfev=600)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    return best.x, time.perf_counter()-t
rm = lambda p: float(np.sqrt(np.mean((ye-p)**2))); mx = lambda p: float(np.max(np.abs(ye-p)))
Ms = list(range(4, 34))+[41, 49, 65]; bs = {}
for M in Ms:
    p, tm = fit_bsp(M); bs[M] = dict(M=M, rmse=rm(p), emax=mx(p), ms=tm*1e3, pred=p)
gm = {}
for K in (1, 2, 3, 4):
    th, tm = fit_gmp(K); p = gmp(xe, th, K); gm[K] = dict(K=K, P=4*K+1, rmse=rm(p), emax=mx(p), ms=tm*1e3, th=th, pred=p)
T3 = pd.DataFrame([dict(Parameters=4*K+1, Bspline=bs[4*K+1]['rmse'], GMPFM=gm[K]['rmse'], Reduction_pct=100*(1-gm[K]['rmse']/bs[4*K+1]['rmse'])) for K in (1, 2, 3, 4)])
T4 = pd.DataFrame([dict(M=M, RMSE=bs[M]['rmse'], MaxErr=bs[M]['emax']) for M in [4,5,9,13,17,21,25,29,33,41,49,65]])
T5 = pd.DataFrame([dict(K=K, Parameters=gm[K]['P'], RMSE=gm[K]['rmse'], MaxErr=gm[K]['emax']) for K in gm])
rows = []
for eps in (0.05, 0.02, 0.01, 0.005):
    pb = min([M for M in Ms if bs[M]['rmse'] <= eps], default=None); pg = min([gm[K]['P'] for K in gm if gm[K]['rmse'] <= eps], default=None)
    rows.append(dict(Tolerance=eps, Bspline=pb, GMPFM=pg, Reduction_pct=(100*(1-pg/pb) if pb and pg else None)))
T6 = pd.DataFrame(rows)
T7 = pd.DataFrame([dict(Parameters=4*K+1, Bspline_ms=bs[4*K+1]['ms'], GMPFM_ms=gm[K]['ms']) for K in (2, 3, 4)])
T8 = pd.DataFrame([dict(i=i+1, a=gm[3]['th'][4*i], c=gm[3]['th'][4*i+1], b=gm[3]['th'][4*i+2], p=gm[3]['th'][4*i+3]) for i in range(3)])
for n, t in [('tab_III', T3), ('tab_IV', T4), ('tab_V', T5), ('tab_VI', T6), ('tab_VII', T7), ('tab_VIII_K3', T8)]: t.to_csv(f'{out}/{n}.csv', index=False)
json.dump(dict(gamma_K3=float(gm[3]['th'][-1])), open(f'{out}/K3_gamma.json', 'w'))
for n in ['III', 'V', 'VI', 'VII']: print('Table', n); print(eval('T'+{'III':'3','V':'5','VI':'6','VII':'7'}[n]).round(6).to_string(index=False))
print(T8.round(4).to_string(index=False), 'gamma K3', gm[3]['th'][-1])
at_bound = [(K, j) for K in gm for j, v in enumerate(gm[K]['th']) if v <= LB(K)[j]+1e-6 or v >= UB(K)[j]-1e-6]
print('parameters at bounds (K, idx):', at_bound)
np.savez(f'{out}/fits.npz', xe=xe, ye=ye, **{f'bsp{M}': bs[M]['pred'] for M in (5, 9, 13, 17)}, **{f'gmp{K}': gm[K]['pred'] for K in gm})
