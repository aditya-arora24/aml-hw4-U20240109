"""Answer 3: give every stock the same vector (the final model's average new-listing vector at each decision date)."""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import exp, features as Fe, models as Mo, rehearse as R

import pandas as pd

texts, emb, sic = exp.setup('bge')
raw = pd.read_parquet('cache/f13_positions.parquet')
comps = pd.read_csv('data/companies.csv')
COLS = ['log_positions', 'log_new', 'new_share', 'new_value_share', 'turnover']
cache = {}


def fit(ctx):
    """Final model (core + 13F additions), then every stock gets its average new-listing vector."""
    if ctx.date not in cache:
        cache[ctx.date] = Fe.build(ctx.date, texts, emb, sic, n_text=24)
    c2, X2 = Fe.augment(ctx, cache[ctx.date], raw, comps, 3)
    S, U = Mo.fit_ensemble(c2, X2, lam_w=1e-3, tau=8.0, lam_r=1e-3, decay=1.0, optimizer='adam', iters=600, lr=0.05,
                           inv_feats=Fe.investor_features(raw, ctx.date, ctx.managers)[COLS], lam_u=1e-3)
    v = np.mean([S[s] for s in ctx.stocks if ctx.listing_dates[s]], axis=0)
    return {s: v for s in ctx.stocks}, U


t1, t2, per = R.run_ipo(fit)
print('identical stock vectors: T1 all %.3f  T1 late %.3f  T2 %.3f' % (t1, np.mean([per[s] for s in exp.LATE]), t2))
