# HW4: Who Should Be in the Room (U20240109, Aditya Arora)

Sixteen-number vectors for 200 institutional investors and 197 stocks. An investor–stock pair is scored by cosine similarity.

**Reproduce the tables** (offline; needs numpy, pandas with pyarrow, and scipy):

```bash
python make_vectors.py data external.parquet
python check_tables.py stocks.csv managers.csv
```

`data/` holds the four course files. They are not included here because the course rules allow only one extra data file. `external.parquet` is that file: SEC EDGAR document metadata, each company's business description with its own name removed, its SIC code, and the bge-base-en-v1.5 embedding of that text.

**Rebuild `external.parquet` from scratch** (needs network access; SEC requires a User-Agent with your name and email: `export SEC_USER_AGENT="Your Name you@example.com"`):

```bash
python fetch_text.py      # EDGAR filings -> cache/texts.parquet
python embed.py bge       # bge-base-en-v1.5 at the pinned revision, run locally, in a torch environment
python build_external.py  # -> external.parquet
```

**Rehearsal tests** of the three evaluation tests on 2025 data, using only information public at each simulated decision date (`rehearse.py`):

```bash
python final_eval.py          # final model and every ablation in design.md (5-seed ensembles)
python baselines_eval.py      # random, breadth, holdings-SVD and text-only baselines
python summarise.py           # means, 90% bootstrap intervals, paired differences
python same_vector_eval.py    # answer 3: every stock given the same vector
```

`exp.py` and `grid.py` are the earlier exploration (L-BFGS optimiser, before the reproducible one); the reported numbers come from the scripts above.

See `design.md` for the design and `answers.md` for the six questions.
