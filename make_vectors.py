"""make_vectors.py: rebuild stocks.csv and managers.csv offline from the supplied files and external.parquet.

    python make_vectors.py [DATA_DIR] [EXTERNAL_PARQUET]        (defaults: data/  external.parquet)

Needs only numpy and pandas (+pyarrow for parquet).  Deterministic across machines: fixed seeds, text components
rounded to 1e-4 and every gradient rounded to 2^-30, so last-bit floating-point differences cannot change the result.

Inputs
  DATA_DIR/holdings.csv, filings.csv, companies.csv, manager_info.csv   (the course files)
  external.parquet (kind='document'): one row per (stock, document): SEC EDGAR filing metadata, the company's business
      description with its own name removed, its SIC code (from that filing's header), and the 768-d embedding of that text by BAAI/bge-base-en-v1.5 at revision
      70e8c52057794ed37381f7da00a03097927500a7 (computed locally by embed.py);
      (kind='investor') 13F features per investor; (kind='extra_holding') positions in other 2025 new listings, both
      from 13F-HR reports filed before 2 March 2026 (fetch_13f.py, build_external.py).
Model (see design.md)
  stock j:     v_j = x_j W + r_j      x_j = [whitened text components, SIC one-hots, new-listing flag, 1]
               r_j = free correction, only for stocks that some investor held in the training data (else 0)
  investor i:  u_i = f_i + z_i A      z_i = features of its full 13F reports (new-listing appetite, breadth, turnover)
  extra items: other 2025 new listings from the investors' full 13F reports (flag and constant only) join the training
               data, so the model learns who buys new listings
  fitted by minimising a weighted logistic loss of  tau * cos(u_i, v_j) + b_j  against "investor i reported stock j" over
  every 2025 quarter-end, investor that filed and stock listed by then, + ridge penalties (Adam, 600 steps, 5 seeds
  aligned and averaged).  b_j is used in training only; the published vectors are u_i and v_j, scored by cosine alone.
Cutoff: only holdings filed before 2026-03-02; annual reports filed before 2026-03-02; each new listing's own
  prospectus filed before its listing date.  The text transformation (PCA) is fitted on texts filed before 2026-03-02.
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

K = 16
CUTOFF = '2026-03-02'
# settings chosen on the 2025 rehearsals (design.md)
N_TEXT = 24          # whitened principal components of the text embeddings
TAU = 8.0            # cosine temperature in the training loss
LAM_W = 1e-3         # ridge on the feature-to-vector map W
LAM_R = 1e-3         # ridge on the per-stock corrections r_j
DECAY = 1.0          # weight of older quarter-ends (1 = all 2025 quarters count equally)
STEPS = 600          # Adam steps
LR = 0.05            # Adam learning rate
QGRID = 2.0 ** -30   # gradients are rounded to this grid (cross-machine reproducibility)
SEEDS = (0, 1, 2, 3, 4)
LAM_U = 1e-3         # ridge on the free part of each investor vector (the rest comes from its 13F features)
INV_COLS = ['inv_log_positions', 'inv_log_new', 'inv_new_share', 'inv_new_value_share', 'inv_turnover']


# ------------------------------------------------------------------------------------------- features
def sic_features(sic):
    sic = pd.Series(sic).fillna(0).astype(int)
    div = pd.cut(sic, [-1, 999, 1499, 1799, 3999, 4999, 5199, 5999, 6799, 8999, 9999],
                 labels=['agri', 'mining', 'constr', 'manuf', 'transp_util', 'wholesale', 'retail', 'finance', 'services', 'public'])
    major = (sic // 100).astype(str)
    return pd.concat([pd.get_dummies(div, prefix='div', dtype=float), pd.get_dummies(major, prefix='sic2', dtype=float)], axis=1)


def stock_features(companies, ext, date, n_text):
    version = 'final' if date >= CUTOFF else 'rehearsal'
    ext = ext[ext.kind == 'document']
    t = ext[(ext.version == 'ipo') | (ext.version == version)].set_index('stock_id').loc[companies.stock_id]
    E = t[[c for c in ext.columns if c.startswith('e') and c[1:].isdigit()]].values.astype(float)
    fdate = t.filing_date.fillna('9999').values
    fit = fdate < date                                           # transformation fitted on texts public at `date`
    mu = E[fit].mean(0)
    _, s, Vt = np.linalg.svd(E[fit] - mu, full_matrices=False)
    k = min(n_text, fit.sum() - 1)
    Z = (E - mu) @ Vt[:k].T / (s[:k] / np.sqrt(fit.sum() - 1))
    for j in range(k):                                           # deterministic sign
        if Z[fit, j][np.argmax(np.abs(Z[fit, j]))] < 0:
            Z[:, j] *= -1
    Z = np.round(Z, 4)       # SVD results differ ~1e-12 across machines/LAPACK builds; rounding makes inputs identical
    X = pd.DataFrame(Z, index=companies.stock_id, columns=[f't{j}' for j in range(k)])
    S = sic_features(t.sic.astype(float).values)
    S.index = companies.stock_id
    X = pd.concat([X, S], axis=1)
    X['new_listing'] = (companies.status != 'established').astype(float).values
    X['const'] = 1.0
    return X


# ------------------------------------------------------------------------------------------- model
def adam_quantized(grad, th0, steps, lr, qgrid):
    """Adam with each gradient rounded to a fixed grid.  Only the gradient involves machine-dependent arithmetic (BLAS
    sums, exp); rounding removes last-bit differences and everything after is elementwise IEEE arithmetic, so the run
    is bit-identical across machines.  (Checked: gradient noise up to 1e-13 relative leaves the result unchanged.)"""
    th = th0.copy()
    m = np.zeros_like(th); v = np.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        g = np.round(grad(th) / qgrid) * qgrid
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        th = th - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return th


def fit_cosine(holdings, filings, stocks, managers, listing_dates, feats, seed, inv_feats, tau=TAU, lam_w=LAM_W,
               lam_r=LAM_R, lam_u=LAM_U, decay=DECAY, steps=STEPS, lr=LR, qgrid=QGRID):
    Xf = feats.loc[stocks].values.astype(float)
    p = Xf.shape[1]
    qs = sorted(filings.quarter_end.unique())
    Ys, Ws = [], []
    for k, q in enumerate(qs):
        w = decay ** (len(qs) - 1 - k)
        filed = set(filings[filings.quarter_end == q].manager_id)
        h = holdings[holdings.quarter_end == q]
        Y = np.zeros((len(managers), len(stocks)))
        Y[pd.Index(managers).get_indexer(h.manager_id), pd.Index(stocks).get_indexer(h.stock_id)] = 1
        mask = np.outer([m in filed for m in managers], [(listing_dates.get(s, '') or '') <= q for s in stocks]).astype(float)
        Ys.append(Y); Ws.append(w * mask)
    Y = np.stack(Ys); Wt = np.stack(Ws)
    pos_weight = (Wt * (1 - Y)).sum() / max((Wt * Y).sum(), 1)
    Wt = Wt * np.where(Y > 0, pos_weight, 1.0)
    Wt /= Wt.sum()
    seen = (Wt.sum((0, 1)) > 0) & (Y.sum((0, 1)) > 0)
    n, m = len(managers), len(stocks)
    rng = np.random.default_rng(seed)
    U0 = rng.standard_normal((n, K)) * 0.1
    W0 = rng.standard_normal((p, K)) * 0.1
    Zi = inv_feats.loc[managers].values.astype(float)
    qz = Zi.shape[1]
    shapes = [(n, K), (p, K), (m, K), (m + 1,), (qz, K)]
    sizes = [a * b for a, b in shapes[:3]] + [m + 1, qz * K]

    def unpack(th):
        out, o = [], 0
        for sh, sz in zip(shapes, sizes):
            out.append(th[o:o + sz].reshape(sh)); o += sz
        return out

    def f(th):
        Uf, Wm, R, b, A = unpack(th)
        U = Uf + Zi @ A                                  # investor = free part + map of its 13F features
        Rm = R * seen[:, None]
        V = Xf @ Wm + Rm
        nu = np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
        nv = np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        Uh, Vh = U / nu, V / nv
        Cm = Uh @ Vh.T
        S = tau * Cm + b[:m][None, :] + b[m]
        sig = 1 / (1 + np.exp(-S))
        L, G = 0.0, np.zeros_like(Cm)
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
        gR = (gV + 2 * lam_r * Rm) * seen[:, None]
        gb = np.concatenate([G.sum(0), [G.sum()]])
        gA = Zi.T @ gU + 2 * lam_w * A
        gUf = gU + 2 * lam_u * Uf
        return L, np.concatenate([gUf.ravel(), gW.ravel(), gR.ravel(), gb, gA.ravel()])

    th0 = np.concatenate([U0.ravel(), W0.ravel(), np.zeros(m * K), np.zeros(m + 1), np.zeros(qz * K)])
    Uf, Wm, R, b, A = unpack(adam_quantized(lambda t: f(t)[1], th0, steps, lr, qgrid))
    U = Uf + Zi @ A
    V = Xf @ Wm + R * seen[:, None]
    return V, U


def unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def procrustes_average(sols):
    """Average the seed solutions after rotating each onto the first (the loss is invariant to a common rotation)."""
    A0 = np.vstack(sols[0])
    acc = A0.copy()
    for V, U in sols[1:]:
        A = np.vstack([V, U])
        P, _, Qt = np.linalg.svd(A.T @ A0)
        acc += A @ (P @ Qt)
    acc = unit(acc)
    m = len(sols[0][0])
    return acc[:m], acc[m:]


# ------------------------------------------------------------------------------------------- main
def main(data_dir='data', ext_path='external.parquet'):
    H = pd.read_csv(os.path.join(data_dir, 'holdings.csv'))
    F = pd.read_csv(os.path.join(data_dir, 'filings.csv'))
    C = pd.read_csv(os.path.join(data_dir, 'companies.csv'))
    M = pd.read_csv(os.path.join(data_dir, 'manager_info.csv'))
    ext = pd.read_parquet(ext_path)
    H, F = H[H.filing_date < CUTOFF], F[F.filing_date < CUTOFF]             # holdings public by the cutoff
    feats = stock_features(C, ext, CUTOFF, N_TEXT)
    stocks, managers = list(C.stock_id), list(M.manager_id)
    listing = dict(zip(C.stock_id, C.listing_date.fillna('')))
    # investors' full 13F reports (filed before the cutoff): features, and holdings of other 2025 new listings, which are
    # added as extra training items (new-listing flag and constant only) so the model learns who buys new listings
    inv = ext[ext.kind == 'investor'].set_index('manager_id')[INV_COLS]
    xh = ext[ext.kind == 'extra_holding']
    xh = xh[xh.filing_date < CUTOFF]
    extra = sorted(xh.stock_id.unique())
    first = xh.groupby('stock_id').first_quarter.first()
    H = pd.concat([H, xh[['quarter_end', 'manager_id', 'stock_id', 'filing_date']]], ignore_index=True)
    xf = pd.DataFrame(0.0, index=extra, columns=feats.columns)
    xf['new_listing'] = 1.0
    xf['const'] = 1.0
    feats = pd.concat([feats, xf])
    listing.update({x: first[x] for x in extra})
    train_stocks = stocks + extra
    sols = []
    for seed in SEEDS:                                   # five seeds, aligned and averaged: less dependence on one start
        V, U = fit_cosine(H, F, train_stocks, managers, listing, feats, seed, inv)
        sols.append((unit(V), unit(U)))
    V, U = procrustes_average(sols)
    V = V[:len(stocks)]                                  # publish the 197 stocks only
    cols = [f'd{j}' for j in range(1, K + 1)]
    s = pd.DataFrame(V, columns=cols); s.insert(0, 'stock_id', stocks)
    u = pd.DataFrame(U, columns=cols); u.insert(0, 'manager_id', managers)
    s.to_csv('stocks.csv', index=False, float_format='%.10f')
    u.to_csv('managers.csv', index=False, float_format='%.10f')
    print(f'wrote stocks.csv ({len(s)} rows) and managers.csv ({len(u)} rows)')


if __name__ == '__main__':
    main(*sys.argv[1:3])
