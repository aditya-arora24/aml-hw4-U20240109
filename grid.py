"""Parallel grid over the cosine model's main settings; one process per configuration, BLAS single-threaded."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
import itertools, json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd


def run(cfg):
    import warnings; warnings.filterwarnings('ignore')
    import exp
    texts, emb, sic = exp.setup(cfg['emb'])
    fk = dict(n_text=cfg['n_text'], sic=cfg.get('sic', True), new_flag=True)
    mk = dict(lam_r=cfg['lam_r'], lam_w=cfg['lam_w'], tau=cfg['tau'], decay=cfg.get('decay', 1.0), seed=cfg.get('seed', 0))
    out = exp.evaluate(exp.cosine_cfg(texts, emb, sic, fk, mk), json.dumps(cfg))
    return out


if __name__ == '__main__':
    emb = sys.argv[1] if len(sys.argv) > 1 else 'bge'
    tag = sys.argv[2] if len(sys.argv) > 2 else 'main'
    if tag == 'main':
        grid = [dict(emb=emb, n_text=n, lam_w=lw, tau=t, lam_r=lr)
                for n, lw, t, lr in itertools.product((16, 24, 32, 48), (1e-3, 1e-2, 1e-1), (5.0, 8.0, 12.0), (1e-3,))]
    else:
        b = dict(emb=emb, n_text=32, lam_w=1e-3, tau=8.0, lam_r=1e-3)
        grid = [dict(b, lam_r=1e-4), dict(b, lam_r=1e-2), dict(b, n_text=24, lam_r=1e-4), dict(b, seed=1), dict(b, seed=2),
                dict(b, decay=0.5), dict(b, n_text=24, seed=1)]
    with Pool(7) as p:
        rows = []
        for o in p.imap_unordered(run, grid):
            rows.append(o); print(o, flush=True)
    df = pd.DataFrame(rows)
    df['T3'] = (df.T3a + df.T3b) / 2
    df['avg'] = (df.T1 + df.T2 + df.T3) / 3
    df.sort_values('avg', ascending=False).to_csv(f'cache/grid_{emb}_{tag}.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
    print(df.sort_values('avg', ascending=False).head(15).to_string(index=False))
