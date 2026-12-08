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


# ------------------------------------------------------------------------------------------- investor features
BASE_PERIOD = '2024-12-31'


def investor_features(raw, date, managers):
    """Investor features from full 13F reports filed before `date` (all securities, options excluded).
    new names = CUSIPs held by some investor in a report after BASE_PERIOD but by none at BASE_PERIOD (in practice new
    listings and spin-offs).  Per investor, from its latest public report: log positions, log count / share of
    positions / share of value in new names, and turnover (share of positions not held in its previous report).
    Standardised across investors (missing -> 0)."""
    pub = raw[raw.filing_date < date]
    base = set(pub.loc[pub.period == BASE_PERIOD, 'cusip'])
    later = pub[pub.period > BASE_PERIOD]
    new_names = set(later.cusip) - base
    rows = {}
    for m, g in pub.groupby('manager_id'):
        periods = sorted(g.period.unique())
        cur = g[g.period == periods[-1]]
        cus = set(cur.cusip)
        isnew = cur.cusip.isin(new_names)
        prev = set(g.loc[g.period == periods[-2], 'cusip']) if len(periods) > 1 else None
        rows[m] = dict(
            log_positions=np.log1p(len(cus)),
            log_new=np.log1p(isnew.sum()),
            new_share=isnew.mean() if len(cur) else np.nan,
            new_value_share=cur.value[isnew].sum() / max(cur.value.sum(), 1e-9),
            turnover=len(cus - prev) / max(len(cus), 1) if prev is not None else np.nan)
    Z = pd.DataFrame.from_dict(rows, orient='index').reindex(managers)
    Z = (Z - Z.mean()) / Z.std(ddof=0).replace(0, 1)
    return Z.fillna(0.0)


# ------------------------------------------------------------------------------------------- extra new-listing items
def _norm_name(s):
    import re
    w = re.sub(r'[^a-z0-9 ]', ' ', str(s).lower().replace("'", '')).split()
    w = [x for x in w if x not in ('inc', 'corp', 'corporation', 'co', 'ltd', 'plc', 'holdings', 'holding', 'group',
                                    'class', 'a', 'the', 'n', 'v', 'nv', 'sa', 'ag', 'llc', 'com', 'ord', 'shs')]
    return ' '.join(w[:2])


def extra_new_listings(raw, date, companies, min_holders=3):
    """Other new listings from full 13F reports filed before `date`: CUSIPs held by nobody at BASE_PERIOD and by at least
    `min_holders` investors in some later public report, excluding names matching one of the 197 stocks.
    Returns holdings rows shaped like holdings.csv (stock_id 'X<cusip>') and each item's first quarter."""
    pub = raw[raw.filing_date < date]
    base = set(pub.loc[pub.period == BASE_PERIOD, 'cusip'])
    later = pub[(pub.period > BASE_PERIOD) & ~pub.cusip.isin(base)]
    ours = set(companies.company_name.map(_norm_name))
    base_names = set(pub.loc[pub.period == BASE_PERIOD, 'name'].map(_norm_name))   # new CUSIP of an old issuer
    later = later[~later.name.map(_norm_name).isin(ours | base_names)]
    holders = later.groupby(['cusip', 'period']).manager_id.nunique().groupby('cusip').max()
    keep = holders[holders >= min_holders].index
    rows = later[later.cusip.isin(keep)].copy()
    rows['stock_id'] = 'X' + rows.cusip
    first = rows.groupby('stock_id').period.min()
    h = rows.rename(columns={'period': 'quarter_end'})[['quarter_end', 'manager_id', 'stock_id', 'value', 'shares', 'filing_date']]
    return h.rename(columns={'value': 'value_usd'}), first


def augment(ctx, feats, raw, companies, min_holders=3):
    """Copy of ctx and feats with the extra new-listing items appended (flag = 1, constant = 1, other features 0)."""
    import copy
    h, first = extra_new_listings(raw, ctx.date, companies, min_holders)
    c = copy.copy(ctx)
    c.holdings = pd.concat([ctx.holdings, h], ignore_index=True)
    c.stocks = list(ctx.stocks) + list(first.index)
    c.listing_dates = dict(ctx.listing_dates, **first.to_dict())
    extra = pd.DataFrame(0.0, index=first.index, columns=feats.columns)
    if 'new_listing' in extra:
        extra['new_listing'] = 1.0
    extra['const'] = 1.0
    return c, pd.concat([feats, extra])
