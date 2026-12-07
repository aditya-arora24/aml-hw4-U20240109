"""Rehearsals of the three HW4 tests on 2025 data, each using only information public at its simulated decision date.

R1/R2  new listings: every 2025H2 listing plays a "new listing".  A model is fitted on holdings filed before that
       listing's IPO date (so it never sees the listing's own holders) and scored on who held it at the first
       quarter-end on/after listing, among investors that filed for that quarter.  Test 2 pairs the scored listings.
R3     new holdings: decision date D, base quarter B, target quarter T.  The model is fitted on holdings filed before D;
       for every investor, stocks trading at B that it did not hold at B are ranked; outcome = held at T.
         R3a: D=2025-09-01, B=2025-06-30, T=2025-12-31  (two quarters ahead, like the real test)
         R3b: D=2025-12-01, B=2025-09-30, T=2025-12-31  (one quarter; includes the first 2025H2 listings as candidates)

A model is a function  fit(ctx) -> (stock_vecs: dict id->vec, mgr_vecs: dict id->vec)  where ctx holds the training
holdings, the decision date and the stock universe.  Cosine is the only score.
"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
H = pd.read_csv(os.path.join(DATA, 'holdings.csv'))
F = pd.read_csv(os.path.join(DATA, 'filings.csv'))
C = pd.read_csv(os.path.join(DATA, 'companies.csv'))
M = pd.read_csv(os.path.join(DATA, 'manager_info.csv'))
QUARTERS = ['2025-03-31', '2025-06-30', '2025-09-30', '2025-12-31']


def auc(score, label):
    """P(random positive outranks random negative), ties count 1/2."""
    label = np.asarray(label, bool)
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(score)
    return (r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def holders(stock, quarter):
    return set(H[(H.stock_id == stock) & (H.quarter_end == quarter)].manager_id)


def filers(quarter):
    return set(F[F.quarter_end == quarter].manager_id)


def first_quarter(listing_date):
    return next(q for q in QUARTERS if q >= listing_date)


class Ctx:
    """Everything a model may see at a decision date."""

    def __init__(self, date, purpose):
        self.date = date                                    # information strictly before this date
        self.purpose = purpose
        self.holdings = H[H.filing_date < date].copy()
        self.filings = F[F.filing_date < date].copy()
        listed = C[(C.status == 'established') | (C.listing_date.fillna('') < date)]
        self.stocks_trading = list(listed.stock_id)        # stocks already listed at the decision date
        self.stocks = list(C.stock_id)                     # every stock still needs a vector
        self.managers = list(M.manager_id)
        self.listing_dates = dict(zip(C.stock_id, C.listing_date.fillna('')))


# ------------------------------------------------------------------------------------------- R1 / R2
def ipo_cases():
    ipo = C[C.status == 'ipo_2025H2'].copy()
    ipo['q'] = ipo.listing_date.map(first_quarter)
    cases = []
    for _, r in ipo.iterrows():
        f = filers(r.q)
        pos = holders(r.stock_id, r.q) & f
        if len(pos) >= 3:
            cases.append(dict(stock=r.stock_id, date=r.listing_date, q=r.q, filers=f, pos=pos))
    return cases


def run_ipo(fit, cache=None):
    """Return (test1 mean AUC, test2 mean pair score, per-listing AUCs)."""
    cases = ipo_cases()
    fits = cache if cache is not None else {}
    vecs = {}
    for cs in cases:
        if cs['date'] not in fits:
            fits[cs['date']] = fit(Ctx(cs['date'], 'ipo'))
        S, Mv = fits[cs['date']]
        vecs[cs['stock']] = (S, Mv)
    t1 = {}
    for cs in cases:
        S, Mv = vecs[cs['stock']]
        inv = sorted(cs['filers'])
        sc = [cos(Mv[i], S[cs['stock']]) for i in inv]
        t1[cs['stock']] = auc(sc, [i in cs['pos'] for i in inv])
    # Test 2: each listing is scored with the vectors from its own decision date
    pair_scores = []
    for a, b in itertools.combinations(cases, 2):
        only_a = sorted(a['pos'] - b['pos'])
        only_b = sorted(b['pos'] - a['pos'])
        if not only_a or not only_b:
            continue
        Sa, Ma = vecs[a['stock']]
        Sb, Mb = vecs[b['stock']]
        res = []
        for i in only_a:
            for j in only_b:
                good = cos(Ma[i], Sa[a['stock']]) + cos(Mb[j], Sb[b['stock']])
                bad = cos(Mb[i], Sb[b['stock']]) + cos(Ma[j], Sa[a['stock']])
                res.append(1.0 if good > bad else 0.5 if good == bad else 0.0)
        pair_scores.append((a['stock'], b['stock'], np.mean(res)))
    run_ipo.pairs = pair_scores
    return np.nanmean(list(t1.values())), np.mean([p[2] for p in pair_scores]), t1


# ------------------------------------------------------------------------------------------- R3
R3 = {'R3a': ('2025-09-01', '2025-06-30', '2025-12-31'), 'R3b': ('2025-12-01', '2025-09-30', '2025-12-31')}


def run_new_holdings(fit, which='R3a'):
    D, B, T = R3[which]
    ctx = Ctx(D, which)
    S, Mv = fit(ctx)
    listed_at_B = set(C[(C.status == 'established') | (C.listing_date.fillna('9') <= B)].stock_id)
    hb = H[H.quarter_end == B].groupby('manager_id').stock_id.apply(set).to_dict()
    ht = H[H.quarter_end == T].groupby('manager_id').stock_id.apply(set).to_dict()
    pop = H[H.quarter_end == B].groupby('stock_id').manager_id.nunique().reindex(sorted(listed_at_B)).fillna(0)
    investors = sorted(filers(T) & filers(B))
    # stocks with fewer than 3 new holders are left out
    new_counts = pd.Series(0, index=sorted(listed_at_B))
    for i in investors:
        for s in ht.get(i, set()) - hb.get(i, set()):
            if s in new_counts.index:
                new_counts[s] += 1
    keep = set(new_counts[new_counts >= 3].index)
    # four popularity groups (by rank, roughly equal size) over the kept stocks
    kp = pop[sorted(keep)]
    grp = pd.Series(pd.qcut(kp.rank(method='first'), 4, labels=False), index=kp.index)
    scores = []
    for i in investors:
        cand = [s for s in sorted(keep) if s not in hb.get(i, set())]
        res = []
        for g in range(4):
            cg = [s for s in cand if grp[s] == g]
            lab = [s in ht.get(i, set()) for s in cg]
            if len(cg) < 3 or all(lab) or not any(lab):
                continue
            res.append(auc([cos(Mv[i], S[s]) for s in cg], lab))
        if res:
            scores.append((i, np.mean(res)))
    run_new_holdings.per_investor = scores
    return np.mean([x[1] for x in scores]), len(scores)


def run_all(fit, name=''):
    t1, t2, per = run_ipo(fit)
    pairs = list(run_ipo.pairs)
    r3a, n3a = run_new_holdings(fit, 'R3a')
    inv3a = list(run_new_holdings.per_investor)
    r3b, n3b = run_new_holdings(fit, 'R3b')
    inv3b = list(run_new_holdings.per_investor)
    out = dict(model=name, T1=round(t1, 4), T2=round(t2, 4), T3a=round(r3a, 4), T3b=round(r3b, 4))
    run_all.detail = dict(t1=per, pairs=pairs, t3a=inv3a, t3b=inv3b)
    return out, per


if __name__ == '__main__':
    cases = ipo_cases()
    print('R1/R2 listings scored:', len(cases), ' listing dates:', len({c['date'] for c in cases}))
    rng = np.random.default_rng(0)

    def random_fit(ctx):
        return ({s: rng.standard_normal(16) for s in ctx.stocks}, {m: rng.standard_normal(16) for m in ctx.managers})
    print(run_all(random_fit, 'random')[0])
