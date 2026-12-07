# Design: one space for investors and stocks (U20240109, Aditya Arora)

**Idea.** Test 1 asks who buys new listings at all; Test 2 which investor fits which listing; Test 3 which held stock an investor adds. A 2026 listing has no holdings, so its vector must come from what the company *is*; an investor's from what it *holds*. I learn investor vectors and a description-to-vector map in one 16-d space, training on cosine itself.

## Data and cutoffs
- **Holdings:** all 2025 quarter-ends, all filed before 2 March 2026 (checked).
- **Text (SEC EDGAR, identified and rate-limited requests):**
  - established company: business section of its latest 10-K/20-F filed before 2 March 2026 (before 1 July 2025 in rehearsals);
  - new listing: its latest S-1/F-1 or amendment filed strictly before listing. Exhibit-only amendments are skipped; the 424B4 (usually listing day) is excluded.
  - 294/297 yield a business section; own name and ticker removed; first 2,500 words kept.
- **SIC:** read from the header of the same dated filing.
- **Embedding:** bge-base-en-v1.5 (pinned revision, run locally), averaged over 180-word passages. No model is asked about a named company.

## Vectors
- **Stock:** v_j = x_jW + r_j. Here x_j is 24 whitened text principal components (PCA fitted only on texts filed before the decision date; 2026 prospectuses are only projected), SIC division and 2-digit one-hots, a new-listing flag and a constant. r_j is a free correction for stocks someone holds (the collaborative part) and is zero for a 2026 listing, whose vector therefore comes from its prospectus, industry and newness.
- **Investor:** u_i is free.
- **Training:** a class-balanced logistic loss of τ·cos(u_i, v_j) + b_j against "i reported j", over every 2025 quarter-end, filing investor and listed stock, with ridge penalties. b_j absorbs popularity in training only.

**Why cosine.** Investors holding *more* of the 197 stocks buy *fewer* new listings (ranking by breadth: AUC 0.39). A dot product rewards big portfolios (a closed-form ridge alternative: 0.69 on late listings, against 0.84). The shared space carries appetite from earlier-listing buyers to similar portfolios.

## Rehearsals
Each uses only information public at its simulated decision date. The 22 late-2025 listings with at least 3 holders act as new listings, each scored by a model fitted on holdings filed before its IPO; only the 4 December ones could see earlier listings' holders, as the real test can ("T1 late"). Test 3 averages June→December and September→December rehearsals. Brackets: 90% bootstrap intervals.

| Model (AUC) | T1 (22) | T1 late (4) | T2 | T3 |
|---|---|---|---|---|
| Random | 0.48 | 0.55 | 0.44 | 0.51 |
| Holdings SVD | 0.22 | 0.22 | 0.55 | 0.62 |
| Text only, no learning | 0.64 | 0.64 | 0.63 | 0.59 |
| **Final** | 0.57 [.52,.63] | 0.84 [.78,.91] | 0.64 [.58,.70] | 0.63 [.61,.65] |

Paired change against the final model (* = 90% interval excludes zero):

| Change | T1 | T1 late | T2 | T3 |
|---|---|---|---|---|
| No new-listing flag | −0.03 | −0.22* | −0.03* | +0.01 |
| No per-stock correction | −0.01 | −0.06 | −0.01 | −0.04* |
| Only 4 of 16 dims | 0.00 | −0.05* | 0.00 | −0.04* |
| Only 8 of 16 dims | +0.02* | +0.01 | +0.03 | −0.01 |
| SIC only / text only | −0.02 / +0.01 | +0.06* / +0.04* | −0.02 / −0.01 | 0.00 / 0.00 |
| 32 text components | 0.00 | +0.03* | −0.01 | +0.01 |

Each component earns its place: the flag carries appetite (Tests 1–2); the correction and all 16 dimensions carry Test 3. Text and SIC overlap, so both are kept for robustness. No alternative wins on all tests, and "T1 late" gains rest on four listings, so I did not chase them. Without an appetite signal (early listings), plain text similarity does best (0.64).

## Reaching 16 dimensions
768-d text vectors become 24 components (16–48 tried; 48 overfitted), mapped with the other features into 16 jointly learned dimensions; appetite is a feature, not a reserved axis. Using only 4 or 8 dimensions costs Test 3. A 36-setting grid chose λ_W = 10⁻³ and τ = 8 (τ = 5 or 12 changes nothing). Seeds move scores ±0.02, so the tables average five aligned seeds.

## Reproducibility
L-BFGS was chaotic: a 10⁻¹² perturbation moved cosines by 0.04. The final optimiser is Adam with gradients rounded to 2⁻³⁰ and text components to 10⁻⁴, so machine-level differences cannot reach the result: tables are identical across reruns, thread counts, numpy 1.26/2.3 and a clean clone. Both tables come from `final_eval.py` and `summarise.py`.
