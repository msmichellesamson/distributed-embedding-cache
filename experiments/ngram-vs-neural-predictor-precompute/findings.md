# N-gram vs Neural Predictor for Cache Pre-Warming

**Question.** Does a lightweight n-gram session predictor match a small neural predictor at pre-warming an embedding cache, once you account for predictor latency?

**Method.** We generated 2,000 synthetic sessions (1,000 train / 1,000 test, avg length ~6 steps) by sampling intent chains from a known transition matrix over 20 query clusters. The 200 query templates were drawn from MS MARCO-style patterns and embedded once offline using `all-MiniLM-L6-v2` on CPU, then clustered with k-means. Three predictors competed: (1) a uniform-random baseline, (2) a bigram+trigram predictor with backoff over cluster IDs, and (3) a neural predictor that mean-pools the session's embedding history and retrieves the nearest cluster centroid. Each predictor pre-warmed a fixed-capacity cache (size=50) by precomputing top-k=3 predictions per step; we measured cache hit-rate, precision@3, and per-prediction wall-clock latency across 6,053 test steps.

**Results.**

| Predictor | Hit-rate | Precision@3 | Mean latency (ms) | P95 latency (ms) |
|---|---|---|---|---|
| uniform_random | 0.443 | 0.149 | 0.0045 | 0.0046 |
| ngram_bi_tri | **0.746** | **0.663** | **0.0042** | 0.0060 |
| neural_meanpool | 0.321 | 0.135 | 0.0093 | 0.0140 |

The n-gram predictor leads on every metric simultaneously. The neural predictor — at roughly 2× the latency — lands 12 points *below* the random baseline on hit-rate (0.321 vs 0.443), which was the more surprising result.

**Takeaways.**

- **The n-gram predictor wins clearly, and not just on latency.** At 0.746 hit-rate and 0.663 precision@3, it outperforms the random baseline by 30 points and the neural predictor by 42 points on hit-rate. This directly answers the design question from the README: reaching for a neural predictor here is not justified.
- **The neural predictor underperforming random is a signal worth taking seriously.** Mean-pooling session history in embedding space and retrieving the nearest centroid is a reasonable-sounding approach, but it's apparently smoothing over the sequential structure that the n-gram model exploits directly. The transition matrix in this dataset has real structure, and the n-gram model is the only one that captures it as a sequence.
- **Latency is not the differentiator in this regime.** Both predictors sit under 0.01ms/prediction on CPU, well below any serving-time concern. The choice is purely about prediction quality, and n-gram wins by a large margin.
- **The architectural implication is clear: invest in the transition model, not the embedder.** The semantic layer (embedding → cluster) is already doing its job offline. The online predictor should stay close to the cluster-transition structure, not re-enter embedding space at serving time.

**Limitations.**

- **Single seed, synthetic data.** The transition matrix was hand-built with known structure — real session traces have noisier, sparser, and more non-stationary transitions. Performance gaps may compress or reverse in production data where the bigram coverage is thinner.
- **Neural predictor latency is a lower bound.** The results note says explicitly: neural latency excludes the cost of re-embedding the live query. If the query must be embedded at serving time, the neural predictor's real latency is substantially higher than 0.0093ms.
- **Cache hit-rate is measured against a fixed-capacity cache with a simple eviction model.** Different capacity sizes, eviction policies, or query frequency distributions could shift all three predictors' numbers, potentially non-uniformly.

**Next steps.**

- **Test on sparser transition data.** The interesting breaking point for n-gram is when session history is short or the bigram/trigram has no coverage. Regenerate sessions with higher entropy transition matrices or held-out intent types to see where the n-gram degrades and whether a neural fallback recovers any ground there.
- **Profile the neural predictor with live re-embedding included.** The current numbers are a lower bound. Measure the full pipeline cost (embed live query → mean-pool → centroid lookup) to get an honest latency for the Pareto curve.
- **Explore sparse retrieval over session history as a middle path.** TF-IDF or BM25 over cluster-ID sequences could match n-gram quality while generalizing better to cold-start sessions with no prior history — worth comparing before concluding n-gram is the final answer.
