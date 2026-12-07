"""Assemble external.parquet: SEC EDGAR document metadata, business text (company name removed), SIC code and the
bge-base-en-v1.5 embedding of the text.  Everything brought in from outside the course files is in this one file."""
import pandas as pd

texts = pd.read_parquet('cache/texts.parquet')
emb = pd.read_parquet('cache/emb_bge.parquet')
ext = texts.merge(emb, on=['stock_id', 'version'], how='left', validate='one_to_one')
ext['sic'] = ext.sic.astype(float)                       # from the header of the dated filing itself
ext = ext.drop(columns=['sic_profile'], errors='ignore')  # today's EDGAR profile: not used, not shipped
ext['embedding_model'] = 'BAAI/bge-base-en-v1.5@70e8c52057794ed37381f7da00a03097927500a7'
assert ext[[c for c in emb.columns if c.startswith('e')]].notna().all().all()
ext.to_parquet('external.parquet', index=False)
print(ext.shape, round(pd.io.common.file_exists('external.parquet') and __import__('os').path.getsize('external.parquet') / 1e6, 2), 'MB')
