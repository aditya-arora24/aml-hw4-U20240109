"""Run model configurations through all rehearsals and print one row per configuration.
Usage: .venv/bin/python exp.py <emb short name>   (configurations are listed in CONFIGS below)"""
import sys
import time

import numpy as np
import pandas as pd

import features as Fe
import models as Mo
import rehearse as R

LATE = ['S149', 'S150', 'S152', 'S153']          # listings whose models had seen holders of earlier 2025H2 listings


def setup(emb_name):
    texts = pd.read_parquet('cache/texts.parquet')
    emb = pd.read_parquet(f'cache/emb_{emb_name}.parquet')
    sic = texts.drop_duplicates('stock_id').set_index('stock_id').sic.astype(float)
    return texts, emb, sic


def evaluate(make_fit, name):
    t = time.time()
    out, per = R.run_all(make_fit, name)
    out['T1late'] = round(np.mean([per[s] for s in LATE]), 4)
    out['sec'] = round(time.time() - t)
    return out


def cosine_cfg(texts, emb, sic, feat_kw, fit_kw):
    cache = {}

    def fit(ctx):
        if ctx.date not in cache:
            cache[ctx.date] = Fe.build(ctx.date, texts, emb, sic, **feat_kw)
        return Mo.fit_cosine(ctx, cache[ctx.date], **fit_kw)
    return fit


if __name__ == '__main__':
    texts, emb, sic = setup(sys.argv[1] if len(sys.argv) > 1 else 'bge')
    base_fit = dict(lam_r=0.001, decay=1.0)
    CONFIGS = [
        ('SIC only', dict(n_text=0), base_fit),
        ('text16 only', dict(n_text=16, sic=False), base_fit),
        ('text16+SIC', dict(n_text=16), base_fit),
        ('text32+SIC', dict(n_text=32), base_fit),
        ('text32+SIC no-new-flag', dict(n_text=32, new_flag=False), base_fit),
        ('text32+SIC no-resid', dict(n_text=32), dict(base_fit, use_resid=False)),
    ]
    rows = []
    for name, fk, mk in CONFIGS:
        rows.append(evaluate(cosine_cfg(texts, emb, sic, fk, mk), name))
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))
