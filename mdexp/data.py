"""Build the Section-V dataset of GMP_FM_24 from the processed CSVs (reconstruction, see README).
x = (G_PO, G_PT, G_FT, dv) with G_PO=G_PB, G_PT=G_PA, G_FT=G_FA, dv = vPT - vPO = dV_PT - dV_PO  (draft Eq. 47).
Positive: ONE observation per lane-change vehicle, taken H seconds before the crossing (H=2 primary; 1 and 3 sensitivity).
Negative: every 'no' row of the same vehicle (3-6 s before the crossing, same original lane = lane keeping)."""
import numpy as np, pandas as pd
FEATS = ['G_PO', 'G_PT', 'G_FT', 'dv']
def load(path, H=2.0, n_neg=5, seed=7):
    d = pd.read_csv(path).sort_values(['vehicle_id', 't']).reset_index(drop=True)
    d['G_PO'], d['G_PT'], d['G_FT'] = d.G_PB, d.G_PA, d.G_FA
    d['dv'] = d.dV_PT - d.dV_PO
    out = []
    for v, g in d.groupby('vehicle_id', sort=False):
        yes = g[g.label == 1]; no = g[g.label == 0]
        dt = float(np.median(np.diff(yes.t.values))); k = int(round(H/dt))      # last yes row = 1 step before crossing
        if len(yes) < k or len(no) == 0: continue
        pos = yes.iloc[[len(yes)-k]]
        if n_neg and len(no) > n_neg: no = no.sample(n_neg, random_state=int(seed)+int(v) % 100000)
        out.append(pd.concat([pos, no]))
    r = pd.concat(out).reset_index(drop=True)
    return r[['vehicle_id', 't', *FEATS, 'label']]
def split(df, seed, fr=(.6, .2, .2)):
    rng = np.random.default_rng(seed); v = df.vehicle_id.unique(); rng.shuffle(v)
    n = len(v); a, b = int(fr[0]*n), int((fr[0]+fr[1])*n)
    s = {k: df[df.vehicle_id.isin(set(x))] for k, x in zip(('train', 'val', 'test'), (v[:a], v[a:b], v[b:]))}
    return s
class Norm:                                    # scaling from TRAINING data only; common out-of-range policy: clip to [0,1]
    def fit(self, X): self.lo, self.hi = X.min(0), X.max(0); self.hi = np.where(self.hi > self.lo, self.hi, self.lo+1); return self
    def __call__(self, X): return np.clip((X-self.lo)/(self.hi-self.lo), 0, 1)
