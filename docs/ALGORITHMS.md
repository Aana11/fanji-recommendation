# Fanji Recommendation Core 3.0 — Algorithm Specification

This document describes the mathematical formulation, compression scheme, zero-shot semantic bridge, async catalog alignment, and multi-stage serving pipeline of **Fanji Recommendation Core 3.0**.

---

## 1. Preference Weighting & Explicit Negative Feedback

Bangumi public collections expose five status codes (`1=WISH`, `2=COLLECT`, `3=DOING`, `4=ON_HOLD`, `5=DROPPED`) and an optional `1..10` rating (`0` = unrated).

- **Positive signal matrix $X^+$**: graded preference weight combining status, explicit rating (`7→0.80, 8→1.00, 9→1.25, 10→1.50`), and exponential recency decay $2^{-\Delta t / H}$ (frozen half-life $H = 3.0$ years for pure self-maintained training).
- **Explicit negative signal matrix $X^-$**: binary indicators for `DROPPED` or ratings in `{1, 2, 3, 4}`. Used directly in both EDLAE negative projection (`neg_penalty = 0.20`) and Mult-VAE++'s dedicated negative encoder branch.

---

## 2. Collaborative & Semantic Base Models

### 2.1 EDLAE Compact (Steck, KDD 2020)

Given item-item Gram matrix $G = (X^+)^\top X^+$ over active items ($\ge 5$ interactions), EDLAE solves the dropout-regularized closed-form objective:

$$P = \left(G + \operatorname{diag}\left(\frac{p}{1-p}\operatorname{diag}(G) + \lambda\right)\right)^{-1}, \qquad B = P \oslash (-\operatorname{diag}(P)^\top), \qquad \operatorname{diag}(B) = 0$$

with frozen hyperparameters $p = 0.60, \lambda = 80$ (20k fresh pool) or $\lambda = 120$ (mixed pool).

**52× Compression (`LowRank_SVD(192) + SparseResidual(80)`)**:
- Factorize $B \approx U V$ via truncated SVD ($r = 192$, $U \in \mathbb{R}^{m \times 192}, V \in \mathbb{R}^{192 \times m}$).
- Compute residual $R = B - U V$ and retain only the top-80 positive entries per row in CSR format.
- Quantize $U, V, R_{\text{data}}$ to `fp16` (`~14.7–16.0 MB` vs `770 MB` dense `fp32`).

**Aligned Zero-Shot Content Bridge**:
To avoid random singular-vector sign mismatch between independent SVDs, we fit a log-degree-weighted Ridge projection directly onto the compressed right factor $V^\top$:

$$W_{\text{EDLAE}} = \arg\min_W \sum_{i \in \mathcal{A}} \log(1 + c_i)\,\|e_i^\top W - v_i^\top\|_2^2 + \gamma_{\text{ed}}\|W\|_F^2, \qquad \gamma_{\text{ed}} = 30.0$$

where $e_i \in \mathbb{R}^{256}$ is the L2-normalized EmbeddingGemma 256D semantic vector of anime $i$. Any untrained brand-new anime $j$ is scored zero-shot via $s_{\text{EDLAE-bridge}}(u, j) = (e_j^\top W_{\text{EDLAE}})\, z_u$.

### 2.2 Mult-VAE++ (Dual Pos/Neg Encoder + Cosine Decoder + Zero-Shot Bridge)

Extends Liang et al. (WWW 2018) with:
- **Dual input encoder**: L2-normalized positive vector $x_u^+$ + explicit negative vector $x_u^-$ projected into `H=512`, `LayerNorm + SiLU`, mean latent $\mu_u \in \mathbb{R}^{256}$. Training-only `enc_logvar` is stripped at export.
- **Cosine-temperature decoder**: $\hat{s}_{u,i} = \frac{\hat{\mu}_u^\top \hat{d}_i}{\tau} + b_i$ ($\tau = 0.12$).
- **Pure-NumPy sparse-gather serving**: encoder weights are stored transposed `(n_act, H)` in `fp16` so CPU inference gathers only the user's ~20–200 interacted rows (`< 2 ms`).
- **Zero-shot bridge**: weighted Ridge map $W_{\text{VAE}} \in \mathbb{R}^{256 \times 256}$ ($\gamma = 20.0$) projecting EmbeddingGemma vectors onto normalized decoder vectors $\hat{d}_i$.

### 2.3 ALS++ (Degree-Scaled Weighted ALS + Closed-Form Fold-In)

Extends Hu et al. (ICDM 2008) and Zhou et al. (AAIM 2008) with log-confidence $c_{ui} = 1 + \alpha \log(1 + 2 r_{ui})$ ($\alpha = 18.0$), degree-scaled regularization $\lambda_u = \lambda |I_u|^{0.15}$ ($d = 128, \lambda = 0.10, 14$ iterations), exact closed-form real-time user fold-in, and Ridge zero-shot factor prediction $W_{\text{ALS}} \in \mathbb{R}^{256 \times 128}$ ($\gamma = 20.0$).

### 2.4 Core 2.3 Content Semantic Baseline

EmbeddingGemma 256D spherical k-means multi-taste clusters (3–6 clusters) + series-capped preference weighting + tag/creator affinity + Bayesian quality + relation boost + MMR diversification ($\lambda = 0.75$).

---

## 3. Async Catalog Compatibility (`core30-fp16-v2`)

Production anime catalogs update weekly via Bangumi Archive + EmbeddingGemma worker while collaborative models retrain on a slower cadence on local GPU. `core30-fp16-v2` decouples the two lifecycles:

1. All active collaborative tables (`edlae_compact.npz`, `multvae_fp16.npz`, `als_fp16.npz`) are keyed by canonical Bangumi **`subject_id`** rather than positional row indices; EDLAE's sparse residual is stored in local active-item coordinates.
2. On startup or hot-reload against a newer EmbeddingGemma snapshot (verified via `embedding_model_sha256` and `dimension = 256`), `Core30ServingEngine` remaps retained `subject_id`s to new array indices, automatically drops removed or newly-NSFW entries, and projects **all newly added untrained anime** through `edlae_bridge_W`, `multvae_bridge_W`, and `als_bridge_W` in `< 50 ms`.

---

## 4. Three-Stage Inference Pipeline

1. **Stage 1 — 5-Channel Bounded Recall (`B = 500`)**: Fair round-robin union across `EDLAE (0.38)`, `Mult-VAE++ (0.28)`, `ALS++ (0.20)`, `Core 2.3 (0.16)`, and `New-Item Zero-Shot Bridge (0.18)`.
2. **Stage 2 — Activity-Adaptive Day-0 Fusion**:
   - Top-tail O(N) normalization (`90th` percentile to max via `np.partition`).
   - Warm items: $(1 - w_c)(0.50\,\tilde{s}_{\text{EDLAE}} + 0.34\,\tilde{s}_{\text{VAE}} + 0.16\,\tilde{s}_{\text{ALS}}) + w_c\,\tilde{s}_{\text{Core23}}$, where $w_c \in \{0.22, 0.14, 0.08\}$ for cold (`≤14`), medium (`15–49`), and active (`>49`) users.
   - Untrained new items: $0.82 \cdot (0.42\,\tilde{s}_{\text{VAE-br}} + 0.26\,\tilde{s}_{\text{EDLAE-br}} + 0.14\,\tilde{s}_{\text{ALS-br}} + 0.18\,\tilde{s}_{\text{Core23}})$.
3. **Stage 3 — Franchise Collapse & DCG-Aware Pareto Reranking**:
   - Strict production invariants: **0 NSFW**, **0 duplicate series**, **0 sequel leaks**, **0 entered-series leaks** (every franchise collapses to its mainline entry anime).
   - Preserves Top-5 pure relevance; guarantees `≥2` zero-shot new anime in slots `[6, 12]` and `≥3` long-tail gems (`ratingTotal < 2000`) in slots `[14, 17, 19]` if not already naturally present, with gentle MMR ($\lambda = 0.92$) on remaining slots.

---

## 5. Key References

1. H. Steck. *Embarrassingly Shallow Autoencoders for Sparse Data*. WWW 2019.
2. H. Steck. *Autoencoders that don't overfit towards the Identity (EDLAE)*. NeurIPS 2020.
3. D. Liang et al. *Variational Autoencoders for Collaborative Filtering (Mult-VAE)*. WWW 2018.
4. Y. Hu, Y. Koren, C. Volinsky. *Collaborative Filtering for Implicit Feedback Datasets*. ICDM 2008.
5. Y. Zhou et al. *Large-Scale Parallel Collaborative Filtering for the Netflix Prize*. AAIM 2008.
6. J. Carbonell, J. Goldstein. *The Use of MMR, Diversity-Based Reranking*. SIGIR 1998.
7. Google DeepMind. *EmbeddingGemma 300M* (`google/embeddinggemma-300m`).
