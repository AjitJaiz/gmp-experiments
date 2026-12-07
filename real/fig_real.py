import sys; sys.argv=['x']; import numpy as np, pandas as pd, pickle, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
src = open('real/fit_real.py').read().split("vehs = E.veh.unique()")[0]; exec(src)
D = pd.read_csv('real/fit_real_results.csv'); rows = []
def get(f, p): return D[(D.family == f) & (D.params == p)].sort_values('rep').heldout_rmse.values
for a, b in [(('GMPFM', 9), ('Gaussian mixture', 9)), (('GMPFM', 9), ('Gaussian mixture', 12)), (('GMPFM', 9), ('B-spline', 9)), (('GMPFM', 9), ('Triangular combination', 9)), (('GMPFM', 13), ('B-spline', 13)), (('GMPFM', 13), ('Gaussian mixture', 12)), (('GMPFM', 17), ('Gaussian mixture', 18)), (('GMPFM', 17), ('B-spline', 17))]:
    x, y = get(*a), get(*b); t, p = stats.ttest_rel(x, y); rows.append(dict(model_a=f'{a[0]} ({a[1]})', model_b=f'{b[0]} ({b[1]})', mean_rmse_a=x.mean(), mean_rmse_b=y.mean(), diff=(x-y).mean(), wins_a=f'{(x<y).sum()}/30', p_raw=p))
S = pd.DataFrame(rows); S.round(4).to_csv('real/fit_real_paired.csv', index=False); print(S.round(4).to_string(index=False))
yf, nf = curve(E); ok = nf >= 30; rng = np.random.default_rng(0); w = np.sqrt(np.minimum(nf, 3000))[ok]; w = w/w.mean(); ug = np.linspace(0, 10, 801); dvg = ug/10*(HI-LO)+LO
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5)); ax[0].scatter(ctr[ok], yf[ok], s=np.clip(nf[ok]/400, 6, 80), c='k', label='observed share of strong adjustments (size ~ samples)')
col = {'B-spline': 'tab:green', 'GMPFM': 'tab:red', 'Gaussian mixture': 'tab:blue', 'Triangular combination': 'tab:orange'}
for fam, K, P in [('B-spline', 9, 9), ('GMPFM', 2, 9), ('Gaussian mixture', 3, 9), ('Triangular combination', 3, 9)]:
    if fam == 'B-spline': a = lsq_linear(bsd(U[ok], K)*w[:, None], yf[ok]*w, bounds=(0, 1)).x; f = lambda u: bsd(u, K)@a
    elif fam == 'GMPFM': f, th = ms(gmp, U[ok], yf[ok], w, K, rng, [1e-5, 0, .05, 1], [20, 10, 10, 12], init4, tail=([.1], [10]))
    elif fam == 'Gaussian mixture': f, th = ms(gm, U[ok], yf[ok], w, K, rng, [1e-5, 0, .05], [1.5, 10, 10], init3)
    else: f, th = ms(tri, U[ok], yf[ok], w, K, rng, [1e-5, 0, .05], [1, 10, 10], init3)
    ax[0].plot(dvg, f(ug), color=col[fam], lw=1.6, label=f'{fam} ({P} params)')
    if fam == 'GMPFM': print('GMPFM K=2 params (a,c,b,p)x2, gamma:', np.round(th, 3), '-> centres in m/s:', [round(th[4*i+1]/10*(HI-LO)+LO, 2) for i in range(2)])
ax[0].set_xlabel('speed difference to leader, dv = v_leader - v_ego (m/s)'); ax[0].set_ylabel('P(strong speed adjustment in next 2 s)'); ax[0].legend(fontsize=7); ax[0].set_title('US-101 (real data): fits at 9 parameters')
T = D.groupby(['family', 'params']).heldout_rmse.agg(['mean', 'std']).reset_index()
for fam in col: t = T[T.family == fam]; ax[1].errorbar(t.params, t['mean'], t['std'], marker='o', color=col[fam], label=fam, ms=3)
ax[1].set_yscale('log'); ax[1].set_xlabel('parameters'); ax[1].set_ylabel('held-out RMSE (30 vehicle splits)'); ax[1].legend(fontsize=7); ax[1].set_title('Accuracy vs parameters')
plt.tight_layout(); plt.savefig('real/fig_real_speed_adjustment.png', dpi=140)
