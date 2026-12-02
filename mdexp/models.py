import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.cluster import KMeans
torch.set_num_threads(1)
def bspl(x, M, q=3):
    """Cubic clamped uniform B-spline basis, x in [0,1] (N,) -> (N,M)  (Cox-de Boor)."""
    ni = M-q-1; kn = torch.cat([torch.zeros(q+1), torch.linspace(0, 1, ni+2)[1:-1], torch.ones(q+1)]).to(x)
    x = x.clamp(0, 1-1e-6)
    B = ((x[:, None] >= kn[None, :-1]) & (x[:, None] < kn[None, 1:])).to(x.dtype)
    for k in range(1, q+1):
        L = (x[:, None]-kn[None, :-k-1])/(kn[None, k:-1]-kn[None, :-k-1]+1e-12)
        R = (kn[None, k+1:]-x[:, None])/(kn[None, k+1:]-kn[None, 1:-k]+1e-12)
        B = L*B[:, :-1]+R*B[:, 1:]
    return B
def score(muLC, muLK, fb=0.5):
    s = muLC+muLK; return torch.where(s > 1e-9, muLC/(s+1e-12), torch.full_like(s, fb))
class Base(nn.Module):
    rules = 0
    def nparams(self): return int(sum(p.numel() for p in self.parameters()))
class MDGMP(Base):
    """Eq.(51)-(53): z_j = sum_k a exp(-sum_d |(x_d-c)/b|^p), mu_j = z^g/(1+z^g). fix_p=2 -> MD-Gau, fix_g=1 -> ablation."""
    def __init__(s, K, Xtr, ytr, seed, fix_p=None, fix_g=None):
        super().__init__(); n = Xtr.shape[1]; s.K, s.n, s.fix_p, s.fix_g = K, n, fix_p, fix_g; P = {}
        for j, cls in enumerate((0, 1)):                           # concept 0 = LK, 1 = LC
            Z = Xtr[ytr == cls]; k = min(K, len(Z)); km = KMeans(k, n_init=1, random_state=seed).fit(Z)
            C = km.cluster_centers_; Bw = np.stack([np.maximum(Z[km.labels_ == i].std(0), 0.08) if (km.labels_ == i).sum() > 2 else np.full(n, .3) for i in range(k)])
            if k < K: C = np.vstack([C, C[np.random.default_rng(seed).integers(0, k, K-k)]+0.05]); Bw = np.vstack([Bw, Bw[:K-k]*1.2])
            P[j] = (C, Bw*1.5)
        s.c = nn.Parameter(torch.tensor(np.stack([P[0][0], P[1][0]]), dtype=torch.float32))
        s.lb = nn.Parameter(torch.log(torch.tensor(np.stack([P[0][1], P[1][1]]), dtype=torch.float32)))
        s.la = nn.Parameter(torch.full((2, K), np.log(0.5)) + .05*torch.randn(2, K, generator=torch.Generator().manual_seed(seed)))
        if fix_p is None: s.lp = nn.Parameter(torch.zeros(2, K, n))              # p = 1+11*sigmoid(lp)  (init ~ 1+11*.5 -> shifted below)
        if fix_g is None: s.lg = nn.Parameter(torch.zeros(2))
        if fix_p is None: s.lp.data.fill_(float(np.log((2-1)/(12-2))))             # p0 = 2
    def p(s): return torch.full((2, s.K, s.n), float(s.fix_p)) if s.fix_p is not None else 1+11*torch.sigmoid(s.lp)
    def g(s): return torch.ones(2) if s.fix_g is not None else torch.exp(s.lg).clamp(0.1, 10)
    def mu(s, X):
        b = torch.exp(s.lb).clamp(0.02, 5); p = s.p(); a = torch.exp(s.la)
        q = (((X[:, None, None, :]-s.c[None])/b[None]).abs().clamp_min(1e-9)**p[None]).sum(-1)       # (N,2,K)
        z = (a[None]*torch.exp(-q)).sum(-1).clamp_min(1e-12); zg = z**s.g()[None]; return zg/(1+zg)
    def forward(s, X): m = s.mu(X); return score(m[:, 1], m[:, 0])
    def reg(s):
        r = (torch.exp(s.lb).clamp(0.02, 5).log()**2).mean()+0.01*(s.g().log()**2).mean()
        if s.fix_p is None: r = r+0.01*((s.p()-2)**2).mean()
        return r
    def paper_nparams(s): return (3*s.n+1)*2*s.K+2 if s.fix_p is None else 2*s.K*(2*s.n+1)+2
class MDBsp(Base):
    """Tensor-product cubic spline membership (Eq.58). nl=True: nonnegative coefficients + same transform (MD-Bsp-NL).
    rank>0: low-rank (CP) 'sparse' variant: mu_j = sum_r a_r prod_d (sum_i alpha_rdi B_i(x_d))."""
    def __init__(s, M=5, n=4, nl=False, rank=0):
        super().__init__(); s.M, s.n, s.nl, s.rank = M, n, nl, rank
        if rank: s.la = nn.Parameter(torch.zeros(2, rank, n, M)); s.lamp = nn.Parameter(torch.zeros(2, rank))
        else: s.la = nn.Parameter(torch.zeros(2, *([M]*n)))
        if nl: s.lg = nn.Parameter(torch.zeros(2)); s.la.data.fill_(-1.0)
    def basis(s, X): return [bspl(X[:, d], s.M) for d in range(s.n)]
    def mu(s, X):
        Bs = s.basis(X)
        if s.rank:
            al = torch.sigmoid(s.la)                                                # (2,R,n,M) in [0,1]
            f = torch.stack([Bs[d] @ al[:, :, d, :].reshape(-1, s.M).T for d in range(s.n)], 0)   # (n,N,2R)
            f = f.reshape(s.n, X.shape[0], 2, s.rank).prod(0)                      # (N,2,R)
            m = (f*torch.sigmoid(s.lamp)[None]).sum(-1)/s.rank*1.0
            return m.clamp(1e-6, 1-1e-6) if not s.nl else m
        al = torch.nn.functional.softplus(s.la) if s.nl else torch.sigmoid(s.la)
        out = []
        for j in range(2):
            t = al[j]                                                                  # contract one dim at a time
            t = torch.einsum('nm,mjkl->njkl', Bs[0], t); t = torch.einsum('nj,njkl->nkl', Bs[1], t)
            t = torch.einsum('nk,nkl->nl', Bs[2], t); t = (Bs[3]*t).sum(-1); out.append(t)
        m = torch.stack(out, 1)
        if s.nl: z = m.clamp_min(1e-9); zg = z**torch.exp(s.lg).clamp(.1, 10)[None]; return zg/(1+zg)
        return m
    def forward(s, X): m = s.mu(X); return score(m[:, 1], m[:, 0])
    def reg(s): return ((torch.sigmoid(s.la)-0.5)**2).mean() if not s.nl else (F.softplus(s.la)**2).mean()*0.1
    def paper_nparams(s): return 2*s.rank*s.n*s.M+2*s.rank if s.rank else 2*s.M**s.n+(2 if s.nl else 0)
class FIS(Base):
    """Zero-order Sugeno, product inference (Eq.49-50), 3 terms per input (81 Cartesian rules), learned consequents w_r in [0,1].
    kind: tri | gau | bsp.  sparse: keep only the R rules with largest total firing strength on TRAINING data."""
    def __init__(s, kind, Xtr, n=4, m=3, M=5, sparse=0, prior=0.5):
        super().__init__(); s.kind, s.n, s.m, s.M = kind, n, m, M
        cen = torch.tensor([0., .5, 1.]).repeat(n, 1)
        if kind == 'tri': s.cen = nn.Parameter(cen.clone()); s.lw = nn.Parameter(torch.full((n, m, 2), np.log(0.5)))
        elif kind == 'gau': s.cen = nn.Parameter(cen.clone()); s.ls = nn.Parameter(torch.full((n, m), np.log(0.25)))
        else:
            g = (torch.arange(M)+0.5)/M; s.la = nn.Parameter(torch.logit(torch.stack([torch.exp(-((g-c)/0.3)**2/2).clamp(.02, .98) for c in (0., .5, 1.)]).repeat(n, 1, 1).reshape(n, m, M)))
        s.rules = m**n; s.register_buffer('mask', torch.ones(m**n))
        s.w = nn.Parameter(torch.full((m**n,), float(np.log(max(prior,1e-3)/(1-max(prior,1e-3)))))); s.idx = torch.cartesian_prod(*[torch.arange(m)]*n)
        if sparse:
            with torch.no_grad():
                Xt = torch.tensor(Xtr, dtype=torch.float32); h = s.fire(Xt).sum(0); keep = torch.topk(h, sparse).indices
                s.mask.zero_(); s.mask[keep] = 1; s.rules = sparse
    def terms(s, X):                                                                  # (N,n,m)
        if s.kind == 'tri':
            w = torch.exp(s.lw); a, c = s.cen-w[..., 0], s.cen+w[..., 1]; x = X[:, :, None]
            return torch.minimum((x-a)/(s.cen-a), (c-x)/(c-s.cen)).clamp(0, 1)
        if s.kind == 'gau': return torch.exp(-((X[:, :, None]-s.cen)**2)/(2*torch.exp(s.ls)**2))
        al = torch.sigmoid(s.la); return torch.stack([bspl(X[:, d], s.M) @ al[d].T for d in range(s.n)], 1)
    def fire(s, X):
        T = s.terms(X); h = torch.ones(X.shape[0], s.m**s.n)
        for d in range(s.n): h = h*T[:, d, s.idx[:, d]]
        return h*s.mask
    def forward(s, X):
        h = s.fire(X); den = h.sum(1); w = torch.sigmoid(s.w)
        return torch.where(den > 1e-9, (h*w).sum(1)/(den+1e-12), torch.full_like(den, 0.5))
    def reg(s): return torch.zeros(())
    def nparams(s):
        q = {'tri': 3, 'gau': 2, 'bsp': s.M}[s.kind]; return q*s.n*s.m+s.rules
    paper_nparams = nparams
def fit(model, Xtr, ytr, Xva, yva, steps=500, lr=0.05, lam=1e-3):
    """Regularized binary cross-entropy (Eq.56), Adam, best-validation-BCE checkpoint. Identical budget for every model."""
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    opt = torch.optim.Adam([{'params': [p for k, p in model.named_parameters() if k != 'w'], 'lr': lr}, {'params': [p for k, p in model.named_parameters() if k == 'w'], 'lr': 4*lr}]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    bce = lambda S, y: F.binary_cross_entropy(S.clamp(1e-6, 1-1e-6), y); best = (1e9, None)
    for it in range(steps):
        opt.zero_grad(); loss = bce(model(Xt), yt)+lam*model.reg(); loss.backward(); opt.step(); sch.step()
        if it % 10 == 9 or it == steps-1:
            with torch.no_grad(): vl = float(bce(model(Xv), yv))
            if vl < best[0]: best = (vl, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1]); return best[0]
