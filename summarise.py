"""Means and 90% bootstrap intervals for every saved rehearsal (cache/final_eval/*.json), plus paired differences
against the final model.  Listings are resampled for Tests 1-2 (a Test-2 pair counts as often as both its listings are
drawn), investors for Test 3; the same draws are used for every model, so differences are paired."""
import glob
import json
import sys

import numpy as np

B = 2000
LATE = ['S149', 'S150', 'S152', 'S153']
recs = {json.load(open(f))['name']: json.load(open(f)) for f in sorted(glob.glob('cache/final_eval/*.json'))}
listings = sorted(recs['final']['t1'])
inv_a = sorted(i for i, _ in recs['final']['t3a'])
inv_b = sorted(i for i, _ in recs['final']['t3b'])
rng = np.random.default_rng(0)
draw_l = [np.bincount(rng.integers(0, len(listings), len(listings)), minlength=len(listings)) for _ in range(B)]
draw_late = [np.bincount(rng.integers(0, 4, 4), minlength=4) for _ in range(B)]
draw_a = [np.bincount(rng.integers(0, len(inv_a), len(inv_a)), minlength=len(inv_a)) for _ in range(B)]
draw_b = [np.bincount(rng.integers(0, len(inv_b), len(inv_b)), minlength=len(inv_b)) for _ in range(B)]
li = {s: k for k, s in enumerate(listings)}


def stats(r):
    t1 = np.array([r['t1'][s] for s in listings])
    late = np.array([r['t1'][s] for s in LATE])
    pa = np.array([li[a] for a, _, _ in r['pairs']]); pb = np.array([li[b] for _, b, _ in r['pairs']])
    ps = np.array([s for _, _, s in r['pairs']])
    a = dict(r['t3a']); b = dict(r['t3b'])
    t3a = np.array([a.get(i, np.nan) for i in inv_a]); t3b = np.array([b.get(i, np.nan) for i in inv_b])
    point = dict(T1=np.nanmean(t1), T1late=late.mean(), T2=ps.mean(), T3=(np.nanmean(t3a) + np.nanmean(t3b)) / 2)
    boot = {k: [] for k in point}
    for wl, wlate, wa, wb in zip(draw_l, draw_late, draw_a, draw_b):
        ok = ~np.isnan(t1)
        boot['T1'].append((wl[ok] * t1[ok]).sum() / wl[ok].sum())
        boot['T1late'].append((wlate * late).sum() / wlate.sum())
        wp = wl[pa] * wl[pb]
        boot['T2'].append((wp * ps).sum() / max(wp.sum(), 1))
        oa, ob = ~np.isnan(t3a), ~np.isnan(t3b)
        boot['T3'].append(((wa[oa] * t3a[oa]).sum() / wa[oa].sum() + (wb[ob] * t3b[ob]).sum() / wb[ob].sum()) / 2)
    return point, {k: np.array(v) for k, v in boot.items()}


S = {n: stats(r) for n, r in recs.items()}
fp, fb = S['final']
order = [n for n in ['base_random', 'base_breadth', 'base_holdings_svd', 'base_text_profile', 'sic_only',
                     'text_only_no_sic', 'no_new_flag', 'no_residual', 'text16', 'text32', 'dims4', 'dims8',
                     'tau5', 'tau12', 'lamw_1e-2'] if n in S]
order += sorted(n for n in S if n not in order and n != 'final') + ['final']
print(f"{'model':20s}" + ''.join(f'{k:>24s}' for k in fp))
for n in order:
    p, b = S[n]
    cells = []
    for k in p:
        lo, hi = np.percentile(b[k], [5, 95])
        if n == 'final':
            cells.append(f'{p[k]:.3f} [{lo:.2f},{hi:.2f}]')
        else:
            d = b[k] - fb[k]
            dlo, dhi = np.percentile(d, [5, 95])
            cells.append(f'{p[k]:.3f} ({p[k] - fp[k]:+.3f} [{dlo:+.2f},{dhi:+.2f}])')
    print(f'{n:20s}' + ''.join(f'{c:>24s}' for c in cells))
if '--json' in sys.argv:
    json.dump({n: {k: dict(point=float(S[n][0][k]), lo=float(np.percentile(S[n][1][k], 5)), hi=float(np.percentile(S[n][1][k], 95)),
                         dlo=float(np.percentile(S[n][1][k] - fb[k], 5)), dhi=float(np.percentile(S[n][1][k] - fb[k], 95)))
                   for k in fp} for n in order}, open('cache/summary.json', 'w'), indent=1)
