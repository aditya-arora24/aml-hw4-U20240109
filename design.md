# Design: one space for investors and stocks (U20240109, Aditya Arora)

**Idea.** The three tests ask different things of the same vectors. Test 1 asks who buys new listings at all. Test 2 asks which investor fits which listing. Test 3 asks which held stock an investor will add. A 2026 listing has no holdings, so its vector must come from what the company *is*; an investor's comes from what it *holds*. I learn investor vectors and a map from company descriptions into one 16-d space, training on cosine itself.

## Data and cutoffs
- **Holdings:** all four 2025 quarter-ends. Every report was filed before 2 March 2026 (checked).
- **Company text, from SEC EDGAR** (identified, rate-limited requests):
  - established company: business section of the latest 10-K/20-F filed before 2 March 2026 (before 1 July 2025 for the rehearsals);
  - new listing: its latest S-1/F-1 or amendment filed strictly before listing. Exhibit-only amendments are skipped; the 424B4, usually filed on listing day, is excluded.
  - 294 of 297 documents yielded a business section. The company's own name and ticker are removed and the first 2,500 words kept.
- **Embedding:** bge-base-en-v1.5 at the pinned revision, run locally, averaged over 180-word passages. No model is asked about a named company.
- **Industry:** SIC codes from EDGAR.

## Vectors
- **Stock:** v_j = x_jW + r_j, where x_j holds:
  - 24 whitened principal components of the text embedding (PCA fitted only on texts filed before the decision date; 2026 prospectuses are only projected);
  - SIC division and 2-digit one-hots, a new-listing flag, and a constant.
  - r_j is a free correction for stocks some investor holds: the collaborative part. A 2026 listing has r_j = 0, so its vector comes entirely from its prospectus, its industry and its newness.
- **Investor:** u_i is free.
- **Training:** a class-balanced logistic loss of τ·cos(u_i, v_j) + b_j against "i reported j", over every 2025 quarter-end, filing investor and listed stock, with ridge penalties on W and r. The bias b_j absorbs popularity in training only and is not published.

**Why cosine.** Investors holding *more* of the 197 stocks buy *fewer* new listings (ranking by breadth gives AUC 0.39). A dot product rewards big portfolios: a closed-form per-investor ridge alternative reached only 0.69 on late listings, against 0.84 here. The shared space also carries appetite from earlier-listing buyers to investors with similar portfolios.

## Rehearsals
Each uses only information public at its simulated decision date.
- **Tests 1–2:** the 22 late-2025 listings with at least 3 holders act as "new listings". Each is scored by a model fitted on holdings filed before its IPO. Only the 4 December listings could see holders of earlier listings, as the real test sees December 2025 holders; they are reported as "T1 late".
- **Test 3:** fit before 1 September 2025, predict new positions June→December (T3a); fit before 1 December 2025, predict September→December (T3b).

| Model (AUC) | T1 | T1 late | T2 | T3a | T3b |
|---|---|---|---|---|---|
| Random | 0.52 | – | 0.51 | 0.47 | 0.49 |
| Holdings SVD only | 0.22 | 0.22 | 0.55 | 0.62 | 0.62 |
| Text only (investor = mean of holdings) | 0.64 | 0.64 | 0.63 | 0.59 | 0.60 |
| Cosine model, SIC only | 0.54 | 0.78 | 0.54 | 0.62 | 0.63 |
| **Final: cosine model, text + SIC** | 0.58 | **0.84** | **0.63** | 0.61 | **0.65** |

Holdings cannot place an unowned listing; text lifts Test 2; appetite, visible once earlier listings have holders, drives Test 1.

## Reaching 16 dimensions
The 768-d text vectors are reduced to 24 components, then mapped linearly, with all features, into 16 jointly learned dimensions. Appetite is a feature, not a reserved axis. Of 16, 24, 32 and 48 components, 16 suited Test 3, 32 suited Test 1, 48 overfitted, and 24 was the most balanced. Dropping the new-listing flag lowered T1 late from 0.85 to 0.82 and Test 2 from 0.64 to 0.62. A 36-setting grid chose λ_W = 10⁻³ and τ = 8. Seeds moved scores by about ±0.02, more than most settings did, so the tables average five seeds after rotating them into alignment.

## Reproducibility
L-BFGS never converged and was chaotic: a 10⁻¹² perturbation changed cosines by 0.04, so another machine would not reproduce the tables. The final optimiser is Adam with every gradient rounded to a 2⁻³⁰ grid. Machine-dependent arithmetic only enters the gradient, so rounding removes it: results are identical under 10⁻¹³ gradient noise, 1 or 8 threads, and numpy 1.26 or 2.3.

## Limits
Twenty-two rehearsal listings (four "late") make estimates noisy; 13F filings show only quarter-end long positions.
