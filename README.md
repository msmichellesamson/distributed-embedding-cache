# distributed-embedding-cache

> Exploring whether predictive precomputation can beat LRU for RAG embedding caches.

## The question I'm exploring

Most production RAG systems treat embedding lookup as a cache problem — but they apply
caching strategies designed for exact-match workloads (LRU, LFU). Embeddings have a
weirder access pattern: a query for `"how do I deploy a model on GKE"` semantically
overlaps with `"deploy LLM kubernetes guide"`, even though they're cache-misses
under exact-match keying.

The vLLM [PagedAttention paper](https://arxiv.org/abs/2309.06180) showed how
much memory waste exists when KV-cache allocation assumes worst-case
sequence lengths. I started wondering: do embedding
caches in retrieval pipelines have an analogous waste problem? And if so, can a small
predictor model proactively warm the cache for likely-next queries?

## Why I care

I keep seeing the same friction in deployed RAG: the embedding model is fast, but
the **cache layer** in front of it is dumb. Cache hit rate is the lever for both
**latency** and **carbon cost** of inference — every cache hit is one fewer GPU
forward pass. I wanted to see how far you can push hit rate with a learned predictor
before the predictor itself eats your savings.

## What's in here

A working scaffold with three pieces:

- `src/core/cache_engine.py` — async cache with semantic + exact-match lookup
- `src/core/similarity_router.py` — routes near-miss queries to nearest cached
  embedding above a similarity threshold
- `src/core/embedding_predictor.py` — lightweight model that predicts likely next
  queries from session history and pre-warms the cache

Plus the boring stuff: Redis cluster backend, gRPC server, Prometheus exporter,
Terraform for GCE + a small k8s manifest. I built this as much to learn the
**ops surface** of a production cache as the algorithm itself.

## What I'm finding (so far)

- Similarity routing is fragile. A threshold of `0.92` cosine looks safe in
  isolation but breaks down when queries are paraphrases of *different* underlying
  intents (e.g. `"reset password"` vs `"reset settings"` are 0.89-0.93 in
  `text-embedding-3-small`).
- The predictor adds latency budget I didn't account for. If precompute happens
  on the request path, you save nothing. It has to be background-only, which
  means staleness is now a thing I have to reason about.
- LRU is a stronger baseline than I expected for sessions with low semantic drift.
- **N-gram vs neural predictor for pre-warming ([findings](experiments/ngram-vs-neural-predictor-precompute/findings.md)):** on 1,000 synthetic test sessions, a bigram+trigram predictor hit 0.746 cache hit-rate and 0.663 precision@3; a mean-pool neural predictor landed at 0.321 — 12 points *below* random (0.443). Both sit under 0.01ms/prediction, so latency isn't the story: mean-pooling session history in embedding space loses the sequential transition structure that n-gram exploits directly.

## What I'd do next

- Replace synthetic traffic with a real dataset (MS MARCO sessions or BEIR query logs) — the n-gram model's advantage likely compresses when real session traces have sparser, noisier transitions, so the interesting question is where it breaks
- Test the n-gram predictor on higher-entropy transition matrices and cold-start sessions (short history, no bigram coverage) to find the regime where a neural fallback might recover ground
- Measure carbon cost properly — wall-clock latency isn't the right denominator, GPU-seconds-saved per cache lookup is
- Profile the neural predictor with live re-embedding included; the current 0.0093ms is a lower bound that excludes the cost of embedding the live query at serving time
- Explore sparse retrieval (BM25 over cluster-ID sequences) as a middle path before concluding n-gram is the final answer

## Status

Early exploration. The architecture works end-to-end; the n-gram vs neural experiment
is the first real benchmark, run on synthetic sessions only. Treat findings as
directional until validated on real retrieval traces.

## References

- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (vLLM, 2023)
- Belady, [*A study of replacement algorithms for a virtual-storage computer*](https://ieeexplore.ieee.org/document/5388441) (IBM, 1966)
- Reimers & Gurevych, [*Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*](https://arxiv.org/abs/1908.10084) (EMNLP, 2019)
- [BEIR benchmark](https://github.com/beir-cellar/beir) — for thinking about realistic retrieval traces
- [vLLM](https://github.com/vllm-project/vllm) — reference implementation of PagedAttention
