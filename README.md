# HW4: Who Should Be in the Room (U20240109, Aditya Arora)

Sixteen-number vectors for 200 institutional investors and 197 stocks. An investor–stock pair is scored by cosine similarity.

**Reproduce the tables** (offline; needs numpy, pandas with pyarrow, and scipy):

```bash
python make_vectors.py data external.parquet
python check_tables.py stocks.csv managers.csv
```

`data/` holds the four course files. They are not included here because the course rules allow only one extra data file. `external.parquet` is that file. It has three kinds of row:

- `document`: SEC EDGAR filing metadata, each company's business description with its own name removed, its SIC code from the filing header, and the bge-base-en-v1.5 embedding of that text;
- `investor`: features of each investor's full 13F reports filed before 2 March 2026, with their accession numbers;
- `extra_holding`: positions in other 2025 new listings, taken from those same reports.

**Rebuild `external.parquet` from scratch** (needs network access; SEC requires a User-Agent with your name and email: `export SEC_USER_AGENT="Your Name you@example.com"`):

```bash
python fetch_text.py      # company filings -> cache/texts.parquet
python embed.py bge       # bge-base-en-v1.5 at the pinned revision, run locally, in a torch environment
python fetch_13f.py       # investors' full 13F-HR reports, 2024Q4-2025Q4 -> cache/f13_positions.parquet
python build_external.py  # -> external.parquet
```

**Rehearsal tests** of the three evaluation tests on 2025 data, using only information public at each simulated decision date (`rehearse.py`):

```bash
python final_eval.py          # final model and every ablation in design.md (5-seed ensembles)
python baselines_eval.py      # random, breadth, holdings-SVD and text-only baselines
python summarise.py           # means, 90% bootstrap intervals, paired differences
python same_vector_eval.py    # answer 3: every stock given the same vector
```

In `final_eval.py`, configuration `aug3_inv` is the submitted model (core + 13F data), and `final` is the core model the ablations compare against. `exp.py` and `grid.py` are the earlier exploration (L-BFGS optimiser, before the reproducible one); the reported numbers come from the scripts above.

See `design.md` for the design and `answers.md` for the six questions.
