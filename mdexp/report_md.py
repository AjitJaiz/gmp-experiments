"""Tables XVI / XVII, statistics, calibration + complexity figures from raw_md.pkl."""
import sys, os, pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
R = pickle.load(open(f'{src}/raw_md.pkl', 'rb')); D = pd.DataFrame([{k: v for k, v in r.items() if k not in ('S_test', 'y_test')} for r in R])
ORDER = ['Tri-FIS', 'Gau-FIS', 'Bsp-FIS', 'Sparse-FIS', 'MD-Gau', 'MD-Bsp', 'MD-Bsp-NL', 'Sparse MD-Bsp', 'MD-GMP', 'Logistic', 'MD-GMP(K=1)', 'MD-GMP(g=1)']
ms = lambda s: f'{s.mean():.3f} ± {s.std():.3f}'
def table(prefix, H, cols):
    d = D[D.H == H]; rows = []
    for m in ORDER:
        g = d[d.model == m]
        if len(g): rows.append({'Model': m, **{c: ms(g[prefix+c]) for c in cols}, 'n_seeds': len(g)})
    return pd.DataFrame(rows)
cols = ['Acc', 'Prec', 'Rec', 'F1', 'BAcc', 'PRAUC', 'ROCAUC', 'Brier']
for H in sorted(D.H.unique()):
    table('in_', H, cols).to_csv(f'{out}/tab_XVI_in_site_H{H:g}.csv', index=False)
    if 'ext_PRAUC' in D: table('ext_', H, cols).to_csv(f'{out}/tab_XVI_external_H{H:g}.csv', index=False)
d = D[D.H == 2.0]; rows = []
for m in ORDER:
    g = d[d.model == m]
    if len(g): rows.append(dict(Model=m, Parameters=f'{g.params.mean():.0f}', Rules=int(g.rules.iloc[0]), Train_s=f'{g.train_s.mean():.1f}', Median_latency_us=f'{g.lat_med_us.mean():.0f}', P95_latency_us=f'{g.lat_p95_us.mean():.0f}', Storage_bytes=int(g.storage_B.iloc[0]), PRAUC=ms(g.in_PRAUC)))
pd.DataFrame(rows).to_csv(f'{out}/tab_XVII_computation.csv', index=False)
# paired tests vs MD-GMP (Holm), PR-AUC and ROC-AUC, H=2
st = []
for met in ('PRAUC', 'ROCAUC', 'Brier'):
    for pre in ('in_', 'ext_'):
        if pre+met not in d: continue
        base = d[d.model == 'MD-GMP'].set_index('seed')[pre+met]; ps = []
        for m in ORDER:
            if m == 'MD-GMP': continue
            o = d[d.model == m].set_index('seed')[pre+met]; ix = base.index.intersection(o.index)
            if len(ix) > 2: t, p = stats.ttest_rel(base[ix], o[ix]); st.append(dict(metric=pre+met, comparison=f'MD-GMP minus {m}', mean_diff=float((base[ix]-o[ix]).mean()), p_raw=float(p), n=len(ix)))
S = pd.DataFrame(st)
for k, g in S.groupby('metric'):
    p = g.p_raw.values; o = np.argsort(p); h = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, (len(p)-r)*p[i]); h[i] = min(1, run)
    S.loc[g.index, 'p_holm'] = h
S.to_csv(f'{out}/stats_paired_vs_MD-GMP_H2.csv', index=False)
# K selected
k = D[(D.H == 2.0) & D.model.isin(['MD-GMP', 'MD-Gau'])].groupby('model').K.value_counts().unstack(fill_value=0); k.to_csv(f'{out}/selected_K_counts.csv')
# calibration (pooled test scores over seeds, H=2)
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); 
for m in ['MD-GMP', 'MD-Gau', 'MD-Bsp-NL', 'Bsp-FIS', 'Logistic']:
    ys = np.concatenate([r['y_test'] for r in R if r['model'] == m and r['H'] == 2.0]); Ss = np.concatenate([r['S_test'] for r in R if r['model'] == m and r['H'] == 2.0])
    b = np.quantile(Ss, np.linspace(0, 1, 9)); bi = np.clip(np.digitize(Ss, b[1:-1]), 0, 7)
    ax[0].plot([Ss[bi == i].mean() for i in range(8)], [ys[bi == i].mean() for i in range(8)], 'o-', label=m)
ax[0].plot([0, .6], [0, .6], 'k--', lw=.8); ax[0].set_xlabel('mean predicted score'); ax[0].set_ylabel('observed lane-change rate'); ax[0].set_title('Calibration (pooled test, H=2 s)'); ax[0].legend(fontsize=7)
dd = d.groupby('model').agg(P=('params', 'first'), pr=('in_PRAUC', 'mean')).reindex([m for m in ORDER if m in set(d.model)])
ax[1].scatter(dd.P, dd.pr); [ax[1].annotate(m, (r.P, r.pr), fontsize=6) for m, r in dd.iterrows()]; ax[1].set_xscale('log'); ax[1].set_xlabel('parameters'); ax[1].set_ylabel('PR-AUC (in-site)'); ax[1].set_title('Accuracy vs parameter count')
plt.tight_layout(); plt.savefig(f'{out}/fig_calibration_complexity.png', dpi=150)
print(open(f'{out}/tab_XVI_in_site_H2.csv').read()); print(pd.read_csv(f'{out}/tab_XVII_computation.csv').to_string(index=False)); print(S.round(4).to_string())
