"""Per-item rehearsal results for the simple baselines (same harness and format as final_eval.py)."""
import json, warnings
warnings.filterwarnings('ignore')
import numpy as np
import exp, features as Fe, models as Mo, rehearse as R

texts, emb, sic = exp.setup('bge')
cache = {}


def text_profile(ctx):
    if ctx.date not in cache:
        cache[ctx.date] = Fe.build(ctx.date, texts, emb, sic, n_text=16, sic=False, new_flag=False)
    return Mo.fit_text_profile(ctx, cache[ctx.date])


def random_fit(ctx):
    rng = np.random.default_rng(0)
    return ({s: rng.standard_normal(16) for s in ctx.stocks}, {m: rng.standard_normal(16) for m in ctx.managers})


for name, fit in [('base_random', random_fit), ('base_breadth', Mo.fit_activity), ('base_holdings_svd', Mo.fit_svd),
                  ('base_text_profile', text_profile)]:
    out = exp.evaluate(fit, name)
    det = R.run_all.detail
    rec = dict(name=name, summary={k: (float(v) if not isinstance(v, str) else v) for k, v in out.items()},
               t1={k: float(v) for k, v in det['t1'].items()}, pairs=[[a, b, float(s)] for a, b, s in det['pairs']],
               t3a=[[i, float(s)] for i, s in det['t3a']], t3b=[[i, float(s)] for i, s in det['t3b']])
    json.dump(rec, open(f'cache/final_eval/{name}.json', 'w'))
    print(rec['summary'], flush=True)
