"""Re-run every configuration reported in design.md with the final pipeline (rounded-gradient Adam, 5-seed ensemble,
dated SIC) and save per-listing / per-pair / per-investor results for bootstrap intervals (cache/final_eval/*.json)."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
import json, sys, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')

FINAL = dict(n_text=24, sic=True, new_flag=True, lam_w=1e-3, tau=8.0, lam_r=1e-3, use_resid=True, k=16, inv=None, lam_u=0.0,
             aug=0)
INV_COLS = {'all': ['log_positions', 'log_new', 'new_share', 'new_value_share', 'turnover'],
            'appetite': ['log_new', 'new_share', 'new_value_share']}
CONFIGS = {
    'final': {},
    'sic_only': dict(n_text=0),
    'text_only_no_sic': dict(sic=False),
    'no_new_flag': dict(new_flag=False),
    'no_residual': dict(use_resid=False),
    'text16': dict(n_text=16),
    'text32': dict(n_text=32),
    'dims8': dict(k=8),
    'dims4': dict(k=4),
    'tau5': dict(tau=5.0),
    'tau12': dict(tau=12.0),
    'lamw_1e-2': dict(lam_w=1e-2),
    'inv_all_lu0': dict(inv='all', lam_u=0.0),
    'inv_all_lu1e-3': dict(inv='all', lam_u=1e-3),
    'inv_all_lu1e-2': dict(inv='all', lam_u=1e-2),
    'inv_all_lu1e-1': dict(inv='all', lam_u=1e-1),
    'inv_app_lu1e-2': dict(inv='appetite', lam_u=1e-2),
    'inv_app_lu1e-1': dict(inv='appetite', lam_u=1e-1),
    'lu1e-2_no_inv': dict(lam_u=1e-2),
    'aug3': dict(aug=3),
    'aug5': dict(aug=5),
    'aug3_inv': dict(aug=3, inv='all', lam_u=1e-3),
}


def run(name):
    import numpy as np
    import pandas as pd
    import exp, features as Fe, models as Mo, rehearse as R
    cfg = dict(FINAL, **CONFIGS[name])
    texts, emb, sic = exp.setup('bge')
    raw13 = pd.read_parquet('cache/f13_positions.parquet') if (cfg['inv'] or cfg['aug']) else None
    comps = pd.read_csv('data/companies.csv')
    cache, icache = {}, {}

    def fit(ctx):
        if ctx.date not in cache:
            cache[ctx.date] = Fe.build(ctx.date, texts, emb, sic, n_text=cfg['n_text'], sic=cfg['sic'], new_flag=cfg['new_flag'])
            if cfg['inv']:                               # investor features as of the decision date
                icache[ctx.date] = Fe.investor_features(raw13, ctx.date, ctx.managers)[INV_COLS[cfg['inv']]]
        c2, X2 = (Fe.augment(ctx, cache[ctx.date], raw13, comps, cfg['aug']) if cfg['aug'] else (ctx, cache[ctx.date]))
        return Mo.fit_ensemble(c2, X2, lam_w=cfg['lam_w'], tau=cfg['tau'], lam_r=cfg['lam_r'], decay=1.0,
                               use_resid=cfg['use_resid'], k=cfg['k'], optimizer='adam', iters=600, lr=0.05,
                               inv_feats=icache.get(ctx.date), lam_u=cfg['lam_u'])
    out = exp.evaluate(fit, name)
    det = R.run_all.detail
    rec = dict(name=name, cfg=cfg, summary={k: (float(v) if not isinstance(v, str) else v) for k, v in out.items()},
               t1={k: float(v) for k, v in det['t1'].items()}, pairs=[[a, b, float(s)] for a, b, s in det['pairs']],
               t3a=[[i, float(s)] for i, s in det['t3a']], t3b=[[i, float(s)] for i, s in det['t3b']])
    json.dump(rec, open(f'cache/final_eval/{name}.json', 'w'))
    return rec['summary']


if __name__ == '__main__':
    names = [a for a in sys.argv[1:] if not a.startswith('--')] or list(CONFIGS)
    procs = int(next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('--procs=')), 7))
    with Pool(procs) as p:
        for s in p.imap_unordered(run, names):
            print(s, flush=True)
