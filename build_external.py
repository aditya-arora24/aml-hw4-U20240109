"""Assemble external.parquet: everything brought in from outside the course files, in one table with a `kind` column.
  kind='document'      one row per (stock, document): SEC EDGAR filing metadata, business text (company name removed),
                       SIC code from that filing's header, and its bge-base-en-v1.5 embedding (e0..e767);
  kind='investor'      one row per investor: features of its full 13F reports filed before 2 March 2026
                       (see features.investor_features), with the accession numbers they came from;
  kind='extra_holding' positions, from full 13F reports filed before 2 March 2026, in other 2025 new listings (CUSIPs
                       that nobody held at the end of 2024; see features.extra_new_listings)."""
import os

import numpy as np
import pandas as pd

import features as Fe

CUTOFF = '2026-03-02'
texts = pd.read_parquet('cache/texts.parquet')
emb = pd.read_parquet('cache/emb_bge.parquet')
docs = texts.merge(emb, on=['stock_id', 'version'], how='left', validate='one_to_one')
docs['sic'] = docs.sic.astype(float)                       # from the header of the dated filing itself
docs = docs.drop(columns=['sic_profile'], errors='ignore')
docs['embedding_model'] = 'BAAI/bge-base-en-v1.5@70e8c52057794ed37381f7da00a03097927500a7'
assert docs[[c for c in emb.columns if c.startswith('e')]].notna().all().all()
docs.insert(0, 'kind', 'document')

raw = pd.read_parquet('cache/f13_positions.parquet')
M = pd.read_csv('data/manager_info.csv')
C = pd.read_csv('data/companies.csv')
Z = Fe.investor_features(raw, CUTOFF, list(M.manager_id))
acc = raw[raw.filing_date < CUTOFF].groupby('manager_id').accession.apply(lambda a: ' '.join(sorted(set(a))))
inv = Z.add_prefix('inv_').rename_axis('manager_id').reset_index()
inv['accession'] = inv.manager_id.map(acc).fillna('')
inv.insert(0, 'kind', 'investor')

h, first = Fe.extra_new_listings(raw, CUTOFF, C)
names = raw.drop_duplicates('cusip').set_index('cusip').name
h = h.assign(first_quarter=h.stock_id.map(first), cusip=h.stock_id.str[1:], issuer=h.stock_id.str[1:].map(names))
h = h.merge(raw[['manager_id', 'period', 'cusip', 'accession']].rename(columns={'period': 'quarter_end'}),
            on=['manager_id', 'quarter_end', 'cusip'], how='left')
h.insert(0, 'kind', 'extra_holding')

ext = pd.concat([docs, inv, h], ignore_index=True)
ext.to_parquet('external.parquet', index=False)
print(ext.kind.value_counts().to_dict(), round(os.path.getsize('external.parquet') / 1e6, 2), 'MB')
