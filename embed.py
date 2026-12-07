"""Embed the business descriptions with approved models (pinned revisions, run locally on CPU).

Each description (company name already removed) is split into ~180-word passages; each passage is embedded and
L2-normalised, and the document vector is the normalised mean of its passages.  The models only ever see the text of a
filing, never a question about a named company.
Run with the .venv-embed environment:  .venv-embed/bin/python embed.py [model ...]
Output: cache/emb_<short>.parquet  (stock_id, version, e0..eD)
"""
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

MODELS = {  # short name: (repo, revision, passage prefix)
    'bge': ('BAAI/bge-base-en-v1.5', '70e8c52057794ed37381f7da00a03097927500a7', ''),
    'gte': ('thenlper/gte-base', '7cb59c7765dcf58720e0e63bdbbf8c10cbba8668', ''),
    'mpnet': ('sentence-transformers/all-mpnet-base-v2', '5681fe04da6e48e851d5dd1af673670cdb299753', ''),
    'minilm': ('sentence-transformers/all-MiniLM-L6-v2', '7dbbc90392e2f80f3d3c277d6e90027e55de9125', ''),
    'e5': ('intfloat/e5-large-v2', 'b322e09026e4ea05f42beadf4d661fb4e101d311', 'passage: '),
}
CHUNK = 180


def chunks(text):
    w = text.split()
    return [' '.join(w[i:i + CHUNK]) for i in range(0, max(len(w), 1), CHUNK)] or ['']


def main(names):
    torch.manual_seed(0)
    torch.set_num_threads(8)
    df = pd.read_parquet('cache/texts.parquet')
    for short in names:
        repo, rev, prefix = MODELS[short]
        model = SentenceTransformer(repo, revision=rev, device='cpu')
        model.max_seq_length = min(model.max_seq_length, 512)
        rows = []
        for _, r in df.iterrows():
            parts = [prefix + c for c in chunks(r.text or '')]
            E = model.encode(parts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
            v = E.mean(0)
            v = v / max(np.linalg.norm(v), 1e-12)
            rows.append([r.stock_id, r.version] + v.astype(np.float32).tolist())
        out = pd.DataFrame(rows, columns=['stock_id', 'version'] + [f'e{k}' for k in range(len(rows[0]) - 2)])
        out.to_parquet(f'cache/emb_{short}.parquet', index=False)
        print(short, out.shape, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['bge', 'gte', 'mpnet', 'minilm', 'e5'])
