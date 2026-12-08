# Design: one space for investors and stocks (U20240109, Aditya Arora)

**Idea.** Test 1 asks who buys new listings at all; Test 2 which investor fits which listing; Test 3 which held stock an investor adds. A 2026 listing has no holdings, so its vector must come from what the company *is*; an investor's from what it *holds*. Both live in one 16-d space, trained on cosine itself.

## Data and cutoffs
- **Course holdings:** all 2025 quarter-ends, filed before 2 March 2026.
- **Company text (SEC EDGAR):** business section of the latest 10-K/20-F filed before 2 March 2026 (1 July 2025 in rehearsals), or of a new listing's latest S-1/F-1 filed before listing (exhibit-only amendments skipped, 424B4 excluded); 294/297 found; own name removed; first 2,500 words. SIC codes come from the same filings' headers.
- **Embedding:** bge-base-en-v1.5 (pinned revision, run locally), averaged over 180-word passages. No model is asked about a named company.
- **Full 13F reports** of the 200 investors (all securities, filed before 2 March 2026) give (a) investor features: new-listing appetite, breadth, turnover; (b) holdings of other 2025 new listings: securities nobody held at end-2024, excluding the 197 stocks and renamed issuers.

## Vectors
- **Stock:** v_j = x_jW + r_j. x_j is 24 whitened text principal components (PCA fitted only on texts filed before the decision date), SIC one-hots, a new-listing flag and a constant. r_j is a free correction for stocks someone holds, zero for a 2026 listing, whose vector comes from its prospectus, industry and newness.
- **Investor:** u_i = f_i + z_iA, a lightly penalised free part plus a map of its 13F features.
- **Training:** class-balanced logistic loss of τ·cos(u_i, v_j) + b_j against "i reported j" over every 2025 quarter-end, filing investor and listed stock, with ridge penalties; b_j (training only) absorbs popularity. The other new listings join as extra items (flag and constant only), teaching the new-listing direction even before any of the 197 listings has holders.

**Why cosine.** Investors holding *more* of the 197 stocks buy *fewer* new listings (breadth AUC 0.39); a dot product rewards big portfolios, and a ridge version scored 0.69 on late listings.

## Rehearsals
Each uses only information public at its decision date, 13F data included. The 22 late-2025 listings with ≥3 holders act as new listings, each scored by a model fitted before its IPO; only the 4 December ones could see earlier listings' holders ("T1 late"). Test 3 averages June→December and September→December. Brackets: 90% bootstrap intervals; random vectors score 0.44–0.55.

| Model (AUC) | T1 (22) | T1 late (4) | T2 | T3 |
|---|---|---|---|---|
| Holdings SVD | 0.22 | 0.22 | 0.55 | 0.62 |
| Text only, no learning | 0.64 | 0.64 | 0.63 | 0.59 |
| Core: text + SIC + flag + correction | 0.57 | 0.84 | 0.64 | 0.63 |
| **Final: core + 13F data** | 0.82 [.80,.85] | 0.86 [.78,.95] | 0.63 [.56,.69] | 0.63 [.61,.65] |

Paired change against the core model (* = 90% interval excludes zero):

| Change | T1 | T1 late | T2 | T3 |
|---|---|---|---|---|
| No new-listing flag | −0.03 | −0.22* | −0.03* | +0.01 |
| No per-stock correction | −0.01 | −0.06 | −0.01 | −0.04* |
| Only 4 / 8 of 16 dims | 0.00 / +0.02* | −0.05* / +0.01 | 0.00 / +0.03 | −0.04* / −0.01 |
| + other new listings | +0.23* | +0.01 | −0.02 | +0.01 |
| + investor 13F features | −0.01 | +0.03 | −0.02 | 0.00 |
| **+ both (final)** | **+0.25*** | **+0.02*** | −0.01 | 0.00 |

The flag carries appetite; the correction and all 16 dimensions carry Test 3. Investor features alone do little: the model cannot link them to new listings it never sees. The extra new listings supply it; together they win Test 1 at no cost elsewhere. "T1 late" rests on four listings, so I did not tune to it.

## Reaching 16 dimensions
768-d text vectors become 24 components (16–48 tried), mapped with everything else into 16 jointly learned dimensions; appetite is a feature, not a reserved axis. Fewer dimensions cost Test 3. A 36-setting grid chose λ_W = 10⁻³, τ = 8. Seeds move scores ±0.02, so the tables average five aligned seeds.

## Reproducibility
L-BFGS was chaotic (a 10⁻¹² perturbation moved cosines by 0.04), so the optimiser is Adam with gradients rounded to 2⁻³⁰ and text components to 10⁻⁴: machine-level differences cannot reach the result. The tables are byte-identical on an Intel Mac and on Plaksha's Linux AMD-EPYC cluster, across thread counts and numpy 1.26/2.3. Result tables: `final_eval.py`, `summarise.py`.
