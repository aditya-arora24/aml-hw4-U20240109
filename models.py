"""Candidate embedding models.  Every model takes a rehearse.Ctx (only information public before ctx.date) plus stock
features, and returns 16-d vectors for every stock and investor.  Scores are cosine only."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

K = 16


# ------------------------------------------------------------------------------------------- holdings
def latest_quarters(ctx):
    """Quarter-ends for which reports are public, most recent last."""
    return sorted(ctx.filings.quarter_end.unique())


def hold_matrix(ctx, stocks, decay=0.5):
    """X[i, j] = sum over public quarters of decay^(age) * 1[i held j], age 0 = newest public quarter."""
    qs = latest_quarters(ctx)
    age = {q: len(qs) - 1 - k for k, q in enumerate(qs)}
    h = ctx.holdings
    X = pd.DataFrame(0.0, index=ctx.managers, columns=stocks)
    for q, g in h.groupby('quarter_end'):
        w = decay ** age[q]
        sub = g[g.stock_id.isin(stocks)]
        X.values[X.index.get_indexer(sub.manager_id), X.columns.get_indexer(sub.stock_id)] += w
    return X


def latest_holdings(ctx):
    """Binary matrix of each investor's newest public report (all 197 columns)."""
    q = latest_quarters(ctx)[-1]
    h = ctx.holdings[ctx.holdings.quarter_end == q]
    Y = pd.DataFrame(0.0, index=ctx.managers, columns=ctx.stocks)
    Y.values[Y.index.get_indexer(h.manager_id), Y.columns.get_indexer(h.stock_id)] = 1.0
    return Y


def unit(A):
    A = np.asarray(A, float)
    return A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-12)


def pack(ctx, S, U):
    return dict(zip(ctx.stocks, S)), dict(zip(ctx.managers, U))


# ------------------------------------------------------------------------------------------- baselines
def fit_activity(ctx, feats=None):
    """Investor direction encodes breadth (number of positions); every stock points the same way."""
    X = hold_matrix(ctx, ctx.stocks_trading, decay=0.0001)
    a = (X.values > 0.5).sum(1).astype(float)
    r = (pd.Series(a).rank().values - 0.5) / len(a)                     # in (0, 1)
    U = np.zeros((len(ctx.managers), K)); U[:, 0] = r; U[:, 1] = np.sqrt(1 - r ** 2)
    S = np.zeros((len(ctx.stocks), K)); S[:, 0] = 1.0
    S += 1e-6 * np.random.default_rng(0).standard_normal(S.shape)
    return pack(ctx, S, U)


def fit_svd(ctx, feats=None, decay=0.5, alpha=0.5):
    """Truncated SVD of the popularity-normalised holdings matrix.  Stocks with no holdings get the mean vector."""
    X = hold_matrix(ctx, ctx.stocks, decay)
    pop = X.values.sum(0)
    Xn = X.values / np.sqrt(np.maximum(pop, 1e-9))[None, :]
    Xn[:, pop == 0] = 0
    Uf, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    U = Uf[:, :K] * s[:K] ** alpha
    V = Vt[:K].T * s[:K] ** (1 - alpha)
    V[pop == 0] = V[pop > 0].mean(0)
    return pack(ctx, V, U)


# ------------------------------------------------------------------------------------------- optimiser
def adam_quantized(grad, th0, steps, lr, qgrid):
    """Adam whose gradient is rounded to a fixed grid before use.  Only the gradient involves machine-dependent
    arithmetic (BLAS sums, exp); rounding it removes last-bit differences, and every later operation is elementwise
    IEEE arithmetic, so the whole trajectory is bit-identical across machines (barring a value landing exactly on a
    rounding boundary)."""
    th = th0.copy()
    m = np.zeros_like(th); v = np.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        g = np.round(grad(th) / qgrid) * qgrid
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        th = th - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return th


# ------------------------------------------------------------------------------------------- joint cosine model
def fit_cosine(ctx, feats, *, tau=8.0, lam_w=1e-2, lam_r=1e-1, use_resid=True, stock_bias=True, decay=0.5,
               pos_weight=None, iters=400, seed=0, optimizer='lbfgs', lr=0.02, qgrid=2.0 ** -30, return_raw=False, k=K,
               inv_feats=None, lam_u=0.0):
    """Learn investor vectors U and a linear map W from stock features so that tau*cos(u_i, x_j W + r_j) + b_j
    predicts holdings (weighted logistic loss over all investor x listed-stock pairs).  r_j is a free correction
    for stocks with holdings history (zero for stocks never seen); b_j absorbs popularity in training only.
    feats: DataFrame indexed by stock_id (all 197 stocks), features public at ctx.date."""
    stocks, mgrs = ctx.stocks, ctx.managers
    Xf = feats.loc[stocks].values.astype(float)
    p = Xf.shape[1]
    qs = latest_quarters(ctx)
    # training targets: every public quarter, newer quarters weigh more; only stocks listed at that quarter-end
    Ys, Ws = [], []
    listed = ctx.listing_dates
    for qi, q in enumerate(qs):
        w = decay ** (len(qs) - 1 - qi)
        filed = set(ctx.filings[ctx.filings.quarter_end == q].manager_id)
        h = ctx.holdings[ctx.holdings.quarter_end == q]
        Y = np.zeros((len(mgrs), len(stocks)))
        Y[pd.Index(mgrs).get_indexer(h.manager_id), pd.Index(stocks).get_indexer(h.stock_id)] = 1
        mask = np.outer([m in filed for m in mgrs], [(listed.get(s, '') or '') <= q for s in stocks]).astype(float)
        Ys.append(Y); Ws.append(w * mask)
    Y = np.stack(Ys); Wt = np.stack(Ws)
    if pos_weight is None:
        pos_weight = (Wt * (1 - Y)).sum() / max((Wt * Y).sum(), 1)
    Wt = Wt * np.where(Y > 0, pos_weight, 1.0)
    Wt /= Wt.sum()
    seen = (Wt.sum((0, 1)) > 0) & (Y.sum((0, 1)) > 0)             # stocks with some holder in training
    n, m = len(mgrs), len(stocks)
    rng = np.random.default_rng(seed)
    U0 = rng.standard_normal((n, k)) * 0.1
    W0 = rng.standard_normal((p, k)) * 0.1
    R0 = np.zeros((m, k))
    b0 = np.zeros(m + 1)
    Zi = inv_feats.loc[mgrs].values.astype(float) if inv_feats is not None else np.zeros((n, 0))
    qz = Zi.shape[1]
    shapes = [(n, k), (p, k), (m, k), (m + 1,), (qz, k)]
    sizes = [a * b for a, b in shapes[:3]] + [m + 1, qz * k]

    def unpack(th):
        out, o = [], 0
        for sh, sz in zip(shapes, sizes):
            out.append(th[o:o + sz].reshape(sh)); o += sz
        return out

    def f(th):
        Uf, Wm, R, b, A = unpack(th)
        U = Uf + Zi @ A                                   # investor = free part + map of its 13F features
        Rm = R * seen[:, None] if use_resid else R * 0
        V = Xf @ Wm + Rm
        nu = np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
        nv = np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        Uh, Vh = U / nu, V / nv
        Cm = Uh @ Vh.T
        bias = (b[:m] if stock_bias else 0 * b[:m])[None, :] + b[m]
        S = tau * Cm + bias
        sig = 1 / (1 + np.exp(-S))
        # loss summed over quarters
        L = 0.0
        G = np.zeros_like(Cm)
        for Yq, Wq in zip(Y, Wt):
            L += np.sum(Wq * (np.logaddexp(0, S) - Yq * S))
            G += Wq * (sig - Yq)
        L += lam_w * np.sum(Wm ** 2) + lam_r * np.sum(Rm ** 2) + 1e-3 * np.sum((nu - 1) ** 2) + 1e-3 * np.sum((nv - 1) ** 2)
        L += lam_u * np.sum(Uf ** 2) + lam_w * np.sum(A ** 2)
        gC = tau * G
        gUh, gVh = gC @ Vh, gC.T @ Uh
        gU = (gUh - np.sum(gUh * Uh, 1, keepdims=True) * Uh) / nu + 2e-3 * (nu - 1) * Uh
        gV = (gVh - np.sum(gVh * Vh, 1, keepdims=True) * Vh) / nv + 2e-3 * (nv - 1) * Vh
        gW = Xf.T @ gV + 2 * lam_w * Wm
        gR = (gV + 2 * lam_r * Rm) * (seen[:, None] if use_resid else 0)
        gb = np.concatenate([G.sum(0) * (1 if stock_bias else 0), [G.sum()]])
        gA = Zi.T @ gU + 2 * lam_w * A
        gUf = gU + 2 * lam_u * Uf
        return L, np.concatenate([gUf.ravel(), gW.ravel(), gR.ravel(), gb, gA.ravel()])

    th0 = np.concatenate([U0.ravel(), W0.ravel(), R0.ravel(), b0, np.zeros(qz * k)])
    if optimizer == 'lbfgs':
        th = minimize(f, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=iters, gtol=1e-9, ftol=1e-12)).x
    else:
        th = adam_quantized(lambda t: f(t)[1], th0, iters, lr, qgrid)
    Uf, Wm, R, b, A = unpack(th)
    U = Uf + Zi @ A
    V = Xf @ Wm + (R * seen[:, None] if use_resid else 0)
    if k < K:                                             # unused dimensions are zero: cosines unchanged
        V = np.hstack([V, np.zeros((len(V), K - k))]); U = np.hstack([U, np.zeros((len(U), K - k))])
    return pack(ctx, V, U)


# ------------------------------------------------------------------------------------------- text-only profile
def fit_text_profile(ctx, feats, decay=1.0, center=True):
    """No learning: a stock is its first 16 text components; an investor is the (centred) average of the stocks it
    holds, so cosine measures how much a stock resembles the investor's portfolio."""
    T = feats[[c for c in feats.columns if c.startswith('t')]].values[:, :K].astype(float)
    X = hold_matrix(ctx, ctx.stocks, decay).values
    mu = T[X.sum(0) > 0].mean(0) if center else 0
    V = T - mu
    U = X @ V / np.maximum(X.sum(1, keepdims=True), 1e-9)
    U[np.abs(U).sum(1) == 0] = 1e-6
    return pack(ctx, V, U)


# ------------------------------------------------------------------------------------------- seed ensemble
def procrustes_average(sols):
    """Average several solutions after rotating each onto the first (the loss is invariant to a common rotation).
    sols: list of (V, U) arrays with unit rows.  Returns unit-row (V, U)."""
    A0 = np.vstack(sols[0])
    acc = A0.copy()
    for V, U in sols[1:]:
        A = np.vstack([V, U])
        P, _, Qt = np.linalg.svd(A.T @ A0)
        acc += A @ (P @ Qt)
    acc = unit(acc)
    m = len(sols[0][0])
    return acc[:m], acc[m:]


def fit_ensemble(ctx, feats, seeds=(0, 1, 2, 3, 4), **kw):
    sols = []
    for s in seeds:
        S, U = fit_cosine(ctx, feats, seed=s, **kw)
        sols.append((unit(np.array([S[x] for x in ctx.stocks])), unit(np.array([U[x] for x in ctx.managers]))))
    V, U = procrustes_average(sols)
    return pack(ctx, V, U)


# ------------------------------------------------------------------------------------------- closed-form linear model
def mips_pad(U, V):
    """Exact dot-product -> cosine embedding: u' = [u, sqrt(Ru^2-|u|^2), 0], v' = [v, 0, sqrt(Rv^2-|v|^2)], so
    cos(u', v') = (u.v) / (Ru Rv) for every pair: cosine ranks exactly as the dot product does."""
    nu, nv = np.linalg.norm(U, axis=1), np.linalg.norm(V, axis=1)
    Ru, Rv = nu.max() * (1 + 1e-6), nv.max() * (1 + 1e-6)
    Up = np.hstack([U, np.sqrt(Ru ** 2 - nu ** 2)[:, None], np.zeros((len(U), 1))])
    Vp = np.hstack([V, np.zeros((len(V), 1)), np.sqrt(Rv ** 2 - nv ** 2)[:, None]])
    return Up, Vp


def cf_factors(ctx, k_cf, decay=1.0):
    """Deterministic SVD factors of the popularity-normalised holdings for stocks with holders; zero rows otherwise."""
    X = hold_matrix(ctx, ctx.stocks, decay)
    pop = X.values.sum(0)
    Xn = X.values / np.sqrt(np.maximum(pop, 1e-9))[None, :]
    Xn[:, pop == 0] = 0
    _, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    Q = Vt[:k_cf].T * np.sqrt(s[:k_cf])
    for j in range(k_cf):
        if Q[np.argmax(np.abs(Q[:, j])), j] < 0:
            Q[:, j] *= -1
    return Q, pop > 0


def fit_linear(ctx, feats, *, k_cf=16, cf_scale=1.0, lam=1.0, lam_bridge=10.0, decay=1.0, rank=14, pos_weight=None,
               bridge=True, return_scores=False, investor_norm=False, center=False, per_investor_balance=False,
               col_center=False):
    """Closed form.  Stock features x_j = [feats_j, cf_j], where cf_j are holdings-SVD factors for stocks with holders
    and, for stocks without, a ridge prediction of those factors from feats (the text -> holdings bridge).  Each investor
    gets a weighted ridge regression beta_i of 'held' on x_j over all public quarter-ends; score s_ij = beta_i . x_j.
    The score matrix is truncated to its best rank-`rank` approximation and padded to 16 dims so cosine = scaled dot."""
    F0 = feats.loc[ctx.stocks].values.astype(float)
    parts = [F0]
    if k_cf:
        Q, seen = cf_factors(ctx, k_cf, decay)
        if bridge:                                        # predict CF factors for unseen stocks from their features
            A = F0[seen]
            Bm = np.linalg.solve(A.T @ A + lam_bridge * np.eye(A.shape[1]), A.T @ Q[seen])
            Q = np.where(seen[:, None], Q, F0 @ Bm)
        parts.append(cf_scale * Q)
    X = np.hstack(parts)
    stocks, mgrs = ctx.stocks, ctx.managers
    qs = latest_quarters(ctx)
    listed = ctx.listing_dates
    YW, WW = np.zeros((len(mgrs), len(stocks))), np.zeros((len(mgrs), len(stocks)))
    for k, q in enumerate(qs):
        w = decay ** (len(qs) - 1 - k)
        filed = np.array([m in set(ctx.filings[ctx.filings.quarter_end == q].manager_id) for m in mgrs])
        h = ctx.holdings[ctx.holdings.quarter_end == q]
        Y = np.zeros((len(mgrs), len(stocks)))
        Y[pd.Index(mgrs).get_indexer(h.manager_id), pd.Index(stocks).get_indexer(h.stock_id)] = 1
        mask = np.outer(filed, [(listed.get(s, '') or '') <= q for s in stocks]).astype(float) * w
        YW += mask * Y
        WW += mask
    # weighted least squares per investor on the quarter-averaged target, positives up-weighted
    Ybar = np.divide(YW, WW, out=np.zeros_like(YW), where=WW > 0)
    if col_center:                                        # remove each stock's popularity (what b_j does in fit_cosine)
        colmean = np.divide((WW * Ybar).sum(0), WW.sum(0), out=np.zeros(WW.shape[1]), where=WW.sum(0) > 0)
        Ybar = Ybar - colmean[None, :]
    Yraw = np.divide(YW, WW, out=np.zeros_like(YW), where=WW > 0)
    if per_investor_balance:                              # each investor's positives weigh as much as its negatives
        pos = (WW * Yraw).sum(1, keepdims=True); neg = (WW * (1 - Yraw)).sum(1, keepdims=True)
        pw = np.where(pos > 0, neg / np.maximum(pos, 1e-9), 1.0)
    else:
        pw = pos_weight if pos_weight is not None else (1 - Yraw[WW > 0].mean()) / max(Yraw[WW > 0].mean(), 1e-9)
    Wt = WW * (1 + (pw - 1) * Yraw)
    p = X.shape[1]
    B = np.zeros((len(mgrs), p))
    for i in range(len(mgrs)):
        w = Wt[i]
        if w.sum() == 0:
            continue
        Xw = X * w[:, None]
        B[i] = np.linalg.solve(X.T @ Xw + lam * np.eye(p), Xw.T @ Ybar[i])
    S = B @ X.T
    if center:
        S = S - S.mean(1, keepdims=True)
    if return_scores:
        return S
    if investor_norm:                                     # unit investors, pad stocks only: cos = (u/|u|).v / R
        rank = 15
    P, sv, Qt = np.linalg.svd(S, full_matrices=False)
    for j in range(rank):
        if Qt[j][np.argmax(np.abs(Qt[j]))] < 0:
            P[:, j] *= -1; Qt[j] *= -1
    U = P[:, :rank] * np.sqrt(sv[:rank])
    V = Qt[:rank].T * np.sqrt(sv[:rank])
    if investor_norm:
        zero = np.linalg.norm(U, axis=1) < 1e-12           # investors with no public report: average direction
        U[zero] = U[~zero].mean(0)
        U = unit(U)
        nv = np.linalg.norm(V, axis=1)
        R = nv.max() * (1 + 1e-6)
        return pack(ctx, np.hstack([V, np.sqrt(R ** 2 - nv ** 2)[:, None]]), np.hstack([U, np.zeros((len(U), 1))]))
    Up, Vp = mips_pad(U, V)
    return pack(ctx, Vp, Up)
