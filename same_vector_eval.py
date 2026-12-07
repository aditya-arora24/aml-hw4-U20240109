"""Answer 3: give every stock the same vector (the final model's average new-listing vector at each decision date)."""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import exp, features as Fe, models as Mo, rehearse as R

texts, emb, sic = exp.setup('bge')
cache = {}


def fit(ctx):
    if ctx.date not in cache:
        cache[ctx.date] = Fe.build(ctx.date, texts, emb, sic, n_text=24)
    S, U = Mo.fit_ensemble(ctx, cache[ctx.date], lam_w=1e-3, tau=8.0, lam_r=1e-3, decay=1.0, optimizer='adam', iters=600, lr=0.05)
    v = np.mean([S[s] for s in ctx.stocks if ctx.listing_dates[s]], axis=0)
    return {s: v for s in ctx.stocks}, U


t1, t2, per = R.run_ipo(fit)
print('identical stock vectors: T1 all %.3f  T1 late %.3f  T2 %.3f' % (t1, np.mean([per[s] for s in exp.LATE]), t2))
