"""Download every document fetch_text.py needs, 4 connections at once (rate limit shared), most important first."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import fetch_text as ft
from edgar import get, submissions

jobs = []
for _, r in ft.C.iterrows():
    meta, rows = submissions(r.sec_cik)
    if r.status == 'established':
        for prio, (v, before) in ((1, ('final', ft.FINAL)), (2, ('rehearsal', ft.REHEARSAL))):
            row = ft.pick(rows, ft.ANNUAL, before)
            if row: jobs.append((prio, ft.doc_url(r.sec_cik, row)))
    else:
        row = ft.pick(rows, ft.PROSPECTUS, r.listing_date)
        if row: jobs.append((0, ft.doc_url(r.sec_cik, row)))
jobs = sorted(set(jobs))
print(len(jobs), 'documents', flush=True)
done = [0]
def work(j):
    get(j[1]); done[0] += 1
    if done[0] % 20 == 0: print(done[0], flush=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(work, jobs))
print('all downloaded', flush=True)
