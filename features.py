"""Stock features public at a decision date: industry codes, a new-listing flag and text embeddings.

Leakage rules:
* established stocks use their annual report filed before the decision date ('rehearsal' version for 2025 rehearsals,
  'final' for 2 March 2026);  new listings use their own prospectus, filed before their listing date;
* any transformation (PCA, scaling) is fitted only on texts filed before the decision date; later texts (e.g. a 2026
  listing's prospectus) are only projected through it.
"""
import numpy as np
import pandas as pd

C = pd.read_csv('data/companies.csv')
FINAL = '2026-03-02'


def sic_features(sic):
    """One-hot SIC division and 2-digit major group."""
    sic = pd.Series(sic).fillna(0).astype(int)
    div = pd.cut(sic, [-1, 999, 1499, 1799, 3999, 4999, 5199, 5999, 6799, 8999, 9999],
                 labels=['agri', 'mining', 'constr', 'manuf', 'transp_util', 'wholesale', 'retail', 'finance', 'services', 'public'])
    major = (sic // 100).astype(str)
    return pd.concat([pd.get_dummies(div, prefix='div', dtype=float), pd.get_dummies(major, prefix='sic2', dtype=float)], axis=1)


def basic(sic_by_stock):
    X = sic_features(C.stock_id.map(sic_by_stock).values)
    X.index = C.stock_id
    X['new_listing'] = (C.status != 'established').astype(float).values
    X['const'] = 1.0
    return X


def text_matrix(texts, emb, date):
    """Embedding per stock as of `date` and the filing date of the text used."""
    version = 'final' if date >= FINAL else 'rehearsal'
    t = texts.merge(emb, on=['stock_id', 'version'])
    t = t[(t.version == 'ipo') | (t.version == version)].set_index('stock_id').loc[C.stock_id]
    E = t[[c for c in emb.columns if c.startswith('e')]].values.astype(float)
    return E, t.filing_date.fillna('9999').values


def sic_asof(texts, date):
    """SIC per stock from the header of the document used at `date` (annual report version or prospectus)."""
    version = 'final' if date >= FINAL else 'rehearsal'
    t = texts[(texts.version == 'ipo') | (texts.version == version)].set_index('stock_id')
    return t.sic.astype(float)


def build(date, texts, emb, sic_by_stock, n_text=24, sic=True, new_flag=True, text_scale=1.0):
    """Feature table (all 197 stocks) for a decision date: whitened top-n_text principal components of the text
    embeddings (fitted on texts filed before `date`), SIC one-hots, new-listing flag, constant."""
    parts = []
    if n_text:
        E, fdate = text_matrix(texts, emb, date)
        fit = fdate < date
        mu = E[fit].mean(0)
        _, s, Vt = np.linalg.svd(E[fit] - mu, full_matrices=False)
        k = min(n_text, fit.sum() - 1)
        Z = (E - mu) @ Vt[:k].T / (s[:k] / np.sqrt(fit.sum() - 1))      # whitened scores
        for j in range(k):                                               # fix sign for reproducibility
            if Z[fit, j][np.argmax(np.abs(Z[fit, j]))] < 0:
                Z[:, j] *= -1
        Z = np.round(Z, 4)   # SVD results differ ~1e-12 across machines/LAPACK builds; rounding makes inputs identical
        parts.append(pd.DataFrame(Z * text_scale, index=C.stock_id, columns=[f't{j}' for j in range(k)]))
    if sic:
        S = sic_features(C.stock_id.map(sic_asof(texts, date)).values)
        S.index = C.stock_id
        parts.append(S)
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=C.stock_id)
    if new_flag:
        X['new_listing'] = (C.status != 'established').astype(float).values
    X['const'] = 1.0
    return X
