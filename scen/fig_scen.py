import pickle, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
sys.path.insert(0, '/home/claude/gmp_exp/scen'); out = sys.argv[1]
import importlib.util
src = open('/home/claude/gmp_exp/scen/run_scen.py').read().split("ug = np.linspace")[0].split("out = sys.argv")[0]
exec("import numpy as np\n"+src.split("SC = {")[0].split("from scipy.optimize")[0]); 
def pk(u, h, c, wl, wr, p): w = np.where(u < c, wl, wr); return h*np.exp(-(np.abs(u-c)/w)**p)
SC = {
 'S0 control: 3 Gaussian peaks': lambda u: np.clip(pk(u, .9, 2, 1, 1, 2)+pk(u, .6, 5, .8, .8, 2)+pk(u, .8, 8, 1.1, 1.1, 2), 0, .98),
 'S1 racing: flat-top brake / hold / sharp accel': lambda u: np.clip(pk(u, .92, 1.4, 1, 1, 6)+pk(u, .6, 5, .8, .8, 1.5)+pk(u, .98, 8, .5, .5, 1), 0, .98),
 'S2 sudden obstacle: brake spike / hold / evasive': lambda u: np.clip(pk(u, .98, 1, .35, .35, 1)+pk(u, .35, 5, 1.6, 1.6, 4)+pk(u, .8, 8.3, .4, .4, 1.5), 0, .98),
 'S3 drone swarm: skewed speed groups': lambda u: np.clip(pk(u, .8, 2, 1.2, .5, 2)+pk(u, .9, 5.2, .4, 1.4, 2)+pk(u, .7, 8.2, .8, .8, 3), 0, .98)}
C = pickle.load(open(f'{out}/curves_seed0.pkl', 'rb')); T = pd.read_csv(f'{out}/rmse_by_params.csv'); ug = np.linspace(0, 10, 2001); dv = ug*6-30
fig, ax = plt.subplots(2, 4, figsize=(17, 7)); col = {'B-spline': 'tab:green', 'GMPFM': 'tab:red', 'Gaussian mixture': 'tab:blue', 'Triangular combination': 'tab:orange'}
for j, s in enumerate(SC):
    a = ax[0, j]; a.plot(dv, SC[s](ug), 'k', lw=2, label='truth')
    for fam, P in [('B-spline', 13), ('GMPFM', 13), ('Gaussian mixture', 12), ('Triangular combination', 12)]: a.plot(dv, C[(s, fam, P)], color=col[fam], lw=1.2, label=f'{fam} ({P})')
    a.set_title(s[:2]+' '+s[3:30], fontsize=9); a.set_xlabel('speed difference (m/s)')
    if j == 0: a.legend(fontsize=6); a.set_ylabel('need for adjustment')
    b = ax[1, j]
    for fam in col: t = T[(T.scenario == s) & (T.family == fam)]; b.errorbar(t.params, t['mean'], t['std'], marker='o', color=col[fam], label=fam, ms=3, lw=1)
    b.set_yscale('log'); b.axhline(.03, color='gray', ls='--', lw=.8); b.set_xlabel('parameters'); 
    if j == 0: b.set_ylabel('RMSE vs truth (mean ± sd)')
plt.tight_layout(); plt.savefig(f'{out}/fig_scenarios.png', dpi=140)
