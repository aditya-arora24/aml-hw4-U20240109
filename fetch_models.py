"""Download the approved sentence-embedding models at the exact pinned revisions (handout table)."""
from huggingface_hub import snapshot_download
import sys
MODELS = {
    'intfloat/e5-large-v2': 'b322e09026e4ea05f42beadf4d661fb4e101d311',
    'BAAI/bge-base-en-v1.5': '70e8c52057794ed37381f7da00a03097927500a7',
    'sentence-transformers/all-mpnet-base-v2': '5681fe04da6e48e851d5dd1af673670cdb299753',
    'sentence-transformers/all-MiniLM-L6-v2': '7dbbc90392e2f80f3d3c277d6e90027e55de9125',
    'thenlper/gte-base': '7cb59c7765dcf58720e0e63bdbbf8c10cbba8668',
}
for repo, rev in MODELS.items():
    if len(sys.argv) > 1 and not any(a in repo for a in sys.argv[1:]):
        continue
    p = snapshot_download(repo, revision=rev, allow_patterns=['*.json', '*.txt', '*.safetensors', 'pytorch_model.bin', 'sentencepiece*', '*.model', '1_Pooling/*', 'modules.json'])
    print(repo, rev[:8], p, flush=True)
