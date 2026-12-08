GitHub: https://github.com/aditya-arora24/aml-hw4-U20240109
Commit: (recorded in the copy submitted on Moodle; a file cannot contain its own commit hash)

# Answers — U20240109, Aditya Arora (working alone)

**1. Why AUC ignores the cosine values.** AUC is the share of (holder, non-holder) pairs in which the holder scores higher, so only order matters: any increasing transformation of the cosines leaves it unchanged. A non-rank alternative is the Brier score (or log-loss) of a calibrated probability, e.g. p = σ(a·cos + b). It shows magnitude: how likely a top investor is to buy, and how many to call. It misleads when holders are rare (predicting "nobody buys" scores well while ranking nothing) and when 2025 calibration does not transfer to 2026.

**2. Objective.** With s_ij = τ·cos(u_i, v_j) + b_j, v_j = x_jW + r_j and u_i = f_i + z_iA, I minimise
Σ_q Σ_(i,j) ω_qij [log(1 + e^(s_ij)) − y_qij·s_ij] + λ_W(‖W‖² + ‖A‖²) + λ_R‖r‖² + λ_U‖f‖² + unit-length penalties on u and v,
where y_qij = 1 if investor i reported stock j at quarter-end q (j also covers other 2025 new listings). A missing holding is a negative ("did not own"), not "unknown", but only for filing investors and stocks listed at q. Sixteen dimensions lose niche tastes and pair-specific history (a recently sold stock).

**3. Identical stock vectors.** Every stock then ranks investors in the same order, so Test 1 can still score well if that order is "who buys new listings at all". In my rehearsal, giving every stock my model's average new-listing vector scored 0.83 on rehearsed Test 1, as high as the full model (0.82), while Test 2 fell to 0.49. On the real test it would be exactly 0.5, since cos(i,A) + cos(j,B) = cos(i,B) + cos(j,A). A high Test 1 score can be pure appetite; Test 2 shows whether vectors know which investor fits which company.

**4. Other decisions.** (a) Follow-on offerings and block trades: the vectors rank investors for a stock that already trades, as in Test 3. Before trusting them I would want a backtest against past follow-on allocations or participation. (b) Peer and comparable-company selection: stock–stock cosine finds companies whose shareholder bases overlap, useful for valuation comparables or spotting activist exposure. I would first check that it agrees with return correlations and analysts' peer lists, and stays stable from quarter to quarter.

**5. Why a reported position may mislead.** (1) 13F shows long US positions at quarter-end only: an investor that bought in the IPO and sold within weeks looks uninterested, and a hedged or index-driven position looks keen. (2) A position can reflect the allocation a bank granted, or a client mandate, rather than the investor's own demand. Positions too small to matter also count as "held". A better test would score position weight, or whether the position survives two more quarters (conviction); better evidence still is book-building orders or roadshow attendance.

**6. If every bank used such tools.** The advantage would shrink. Everyone would draw on the same public 13F data, so every bank would call the same investors, those investors' attention and allocations would be stretched, and the edge would move to private data (order books, meeting notes) and relationships. Overlooked investors would become a contrarian opportunity. Investors might hold or file strategically, and companies might pick banks for their investor networks. The tools could also become self-fulfilling: whoever the model ranks gets called and allocated, so future training data mostly confirms the model.
