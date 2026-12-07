"""Experiment: N-gram vs neural predictor for cache pre-warming.

Question (from plan): Does a lightweight n-gram session predictor match a
small neural predictor at pre-warming an embedding cache, once you account
for predictor latency?

Method summary: Generate synthetic session traces from a known transition
matrix over ~200 query templates (so there is real sequential structure).
Cluster the query embeddings once with MiniLM. Then compare three next-cluster
predictors driving a fixed-capacity precompute cache:
  (1) uniform-random baseline
  (2) bigram+trigram over cluster IDs with stupid-backoff
  (3) neural: mean-pool session embeddings, nearest cluster centroid

We measure hit-rate at cache capacity 50 with top-k=3 precompute per step,
precision@3 of next-cluster prediction, and wall-clock ms per prediction.

Outputs land in experiments/ngram-vs-neural-predictor-precompute/:
  - results.json   : headline metrics per predictor
  - pareto.png     : hit-rate vs predictor latency scatter
  - findings.md    : short human-readable summary auto-generated here

Read results.json first; pareto.png shows whether the neural predictor is
worth its cost.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = Path("experiments/ngram-vs-neural-predictor-precompute")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------- config -----------------------------
N_TEMPLATES = 200
N_CLUSTERS = 20
N_SESSIONS = 2000
AVG_SESSION_LEN = 6
CACHE_CAPACITY = 50
TOP_K_PRECOMPUTE = 3


# ----------------------------- data -------------------------------
QUERY_SEEDS = [
    "how to", "what is", "best way to", "define", "difference between",
    "symptoms of", "causes of", "treatment for", "price of", "review of",
    "history of", "meaning of", "example of", "guide to", "tutorial for",
    "compare", "alternatives to", "benefits of", "risks of", "recipe for",
]

TOPICS = [
    "python packaging", "kubernetes networking", "rust borrow checker",
    "transformer attention", "diffusion models", "sqlite vacuum",
    "postgres index", "nginx reverse proxy", "tls handshake",
    "grpc streaming", "redis persistence", "prometheus histogram",
    "docker multistage", "terraform state", "aws iam policy",
    "llm fine tuning", "rlhf reward model", "vector database",
    "embedding drift", "cache eviction", "load balancer", "cdn edge",
    "systemd unit", "linux cgroups", "ebpf tracing", "wasm runtime",
    "golang generics", "jax pytree", "numpy broadcasting", "pandas pivot",
    "matplotlib colormap", "scikit learn pipeline", "pytorch dataloader",
    "huggingface dataset", "sentence transformers", "faiss ivfpq",
    "cosine similarity", "bm25 ranking", "query expansion", "rerankers",
]


def build_templates(n: int) -> list[str]:
    rng = random.Random(SEED)
    out = []
    while len(out) < n:
        s = rng.choice(QUERY_SEEDS)
        t = rng.choice(TOPICS)
        q = f"{s} {t}"
        out.append(q)
    return out[:n]


def embed_templates(templates: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    embs = model.encode(templates, batch_size=64, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)
    return embs.astype(np.float32)


def cluster_templates(embs: np.ndarray, k: int):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=5)
    labels = km.fit_predict(embs)
    centroids = km.cluster_centers_.astype(np.float32)
    # renormalize centroids for cosine
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9)
    return labels, centroids


def build_transition_matrix(k: int, rng: np.random.Generator) -> np.ndarray:
    """Sparse-ish transition matrix: each cluster strongly prefers ~3 successors."""
    T = rng.random((k, k)) ** 8  # make it peaky
    # add structured preferred successors
    for i in range(k):
        prefs = rng.choice(k, size=3, replace=False)
        for p in prefs:
            T[i, p] += 2.0
    T = T / T.sum(axis=1, keepdims=True)
    return T


def generate_sessions(labels: np.ndarray, T: np.ndarray, n_sessions: int,
                      avg_len: int, rng: np.random.Generator):
    """Return list of sessions; each session is list of (query_idx, cluster_id)."""
    k = T.shape[0]
    # index query templates by cluster
    by_cluster: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(labels):
        by_cluster[int(c)].append(i)

    sessions = []
    for _ in range(n_sessions):
        length = max(2, int(rng.poisson(avg_len)))
        current = int(rng.integers(0, k))
        s = []
        for _step in range(length):
            qlist = by_cluster[current]
            q_idx = int(rng.choice(qlist))
            s.append((q_idx, current))
            current = int(rng.choice(k, p=T[current]))
        sessions.append(s)
    return sessions


# --------------------------- predictors ---------------------------

class UniformPredictor:
    name = "uniform_random"

    def __init__(self, k: int):
        self.k = k

    def fit(self, train_sessions):
        pass

    def predict(self, history_clusters: list[int], top_k: int) -> list[int]:
        return list(np.random.choice(self.k, size=top_k, replace=False))


class NgramPredictor:
    """Trigram with bigram and unigram backoff (stupid backoff)."""
    name = "ngram_bi_tri"

    def __init__(self, k: int, alpha: float = 0.4):
        self.k = k
        self.alpha = alpha
        self.tri: dict[tuple[int, int], Counter] = defaultdict(Counter)
        self.bi: dict[int, Counter] = defaultdict(Counter)
        self.uni: Counter = Counter()

    def fit(self, train_sessions):
        for s in train_sessions:
            clusters = [c for _, c in s]
            for c in clusters:
                self.uni[c] += 1
            for a, b in zip(clusters, clusters[1:]):
                self.bi[a][b] += 1
            for a, b, c in zip(clusters, clusters[1:], clusters[2:]):
                self.tri[(a, b)][c] += 1

    def _score(self, history: list[int]) -> np.ndarray:
        scores = np.zeros(self.k, dtype=np.float32)
        used = False
        if len(history) >= 2:
            key = (history[-2], history[-1])
            if key in self.tri:
                ctr = self.tri[key]
                total = sum(ctr.values())
                for c, v in ctr.items():
                    scores[c] = v / total
                used = True
        if not used and len(history) >= 1:
            key = history[-1]
            if key in self.bi:
                ctr = self.bi[key]
                total = sum(ctr.values())
                for c, v in ctr.items():
                    scores[c] = self.alpha * (v / total)
                used = True
        if not used:
            total = sum(self.uni.values()) or 1
            for c, v in self.uni.items():
                scores[c] = self.alpha * self.alpha * (v / total)
        return scores

    def predict(self, history_clusters: list[int], top_k: int) -> list[int]:
        scores = self._score(history_clusters)
        return list(np.argsort(-scores)[:top_k])


class NeuralPredictor:
    """Mean-pool session embeddings, nearest centroid in cosine space."""
    name = "neural_meanpool"

    def __init__(self, k: int, query_embs: np.ndarray, centroids: np.ndarray):
        self.k = k
        self.query_embs = query_embs  # [N, D], normalized
        self.centroids = centroids    # [K, D], normalized

    def fit(self, train_sessions):
        pass

    def predict_from_history_queries(self, history_q_idx: list[int], top_k: int) -> list[int]:
        if not history_q_idx:
            return list(np.random.choice(self.k, size=top_k, replace=False))
        pooled = self.query_embs[history_q_idx].mean(axis=0)
        n = np.linalg.norm(pooled) + 1e-9
        pooled = pooled / n
        sims = self.centroids @ pooled
        return list(np.argsort(-sims)[:top_k])


# --------------------------- simulation ---------------------------

def simulate(sessions, predictor, by_cluster, capacity: int, top_k: int,
             use_query_history: bool = False):
    """
    Walk through each session step-by-step. Before query t arrives we call the
    predictor on the history so far to get top_k predicted *cluster* IDs. We
    then precompute (i.e. insert into cache) one representative query embedding
    per predicted cluster. A hit occurs if the actual query at step t belongs
    to a cluster currently in cache. LRU eviction.
    """
    hits = 0
    total = 0
    precision_hits = 0
    precision_total = 0
    cache: deque = deque()  # stores cluster IDs (rep of cached entry)
    cache_set: set = set()
    latencies_ms = []

    for session in sessions:
        cache.clear()
        cache_set.clear()
        history_clusters: list[int] = []
        history_q: list[int] = []
        for step, (q_idx, true_cluster) in enumerate(session):
            # predict before seeing this query (except step 0 => cold start, predict blind)
            t0 = time.perf_counter()
            if use_query_history:
                preds = predictor.predict_from_history_queries(history_q, top_k)
            else:
                preds = predictor.predict(history_clusters, top_k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            # precision@k w.r.t. the actual next cluster
            precision_total += 1
            if true_cluster in preds:
                precision_hits += 1

            # precompute: insert predicted clusters into cache
            for p in preds:
                if p in cache_set:
                    # refresh LRU position
                    try:
                        cache.remove(p)
                    except ValueError:
                        pass
                    cache.append(p)
                else:
                    cache.append(p)
                    cache_set.add(p)
                    while len(cache) > capacity:
                        evicted = cache.popleft()
                        cache_set.discard(evicted)

            # now the real query arrives
            total += 1
            if true_cluster in cache_set:
                hits += 1
                # LRU bump
                try:
                    cache.remove(true_cluster)
                    cache.append(true_cluster)
                except ValueError:
                    pass

            history_clusters.append(true_cluster)
            history_q.append(q_idx)

    return {
        "hit_rate": hits / max(total, 1),
        "precision_at_k": precision_hits / max(precision_total, 1),
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)),
        "n_predictions": len(latencies_ms),
    }


# ------------------------------ main ------------------------------

def main():
    print("[step 1/6] building query templates...")
    templates = build_templates(N_TEMPLATES)
    print(f"  built {len(templates)} templates")

    print("[step 2/6] embedding templates with MiniLM (CPU, one-time)...")
    t0 = time.perf_counter()
    embs = embed_templates(templates)
    print(f"  embedded in {time.perf_counter() - t0:.1f}s, shape={embs.shape}")

    print(f"[step 3/6] clustering into {N_CLUSTERS} intent clusters...")
    labels, centroids = cluster_templates(embs, N_CLUSTERS)
    by_cluster = defaultdict(list)
    for i, c in enumerate(labels):
        by_cluster[int(c)].append(i)
    cluster_sizes = sorted(len(v) for v in by_cluster.values())
    print(f"  cluster sizes min/median/max = {cluster_sizes[0]}/"
          f"{cluster_sizes[len(cluster_sizes)//2]}/{cluster_sizes[-1]}")

    print("[step 4/6] generating synthetic session traces...")
    rng = np.random.default_rng(SEED)
    T = build_transition_matrix(N_CLUSTERS, rng)
    sessions = generate_sessions(labels, T, N_SESSIONS, AVG_SESSION_LEN, rng)
    split = int(0.5 * len(sessions))
    train_sessions = sessions[:split]
    test_sessions = sessions[split:]
    total_steps = sum(len(s) for s in test_sessions)
    print(f"  {len(train_sessions)} train / {len(test_sessions)} test sessions, "
          f"{total_steps} test steps")

    print("[step 5/6] fitting & simulating predictors...")

    predictors_results = {}

    # uniform baseline
    uni = UniformPredictor(N_CLUSTERS)
    uni.fit(train_sessions)
    print("  simulating uniform_random...")
    r = simulate(test_sessions, uni, by_cluster, CACHE_CAPACITY, TOP_K_PRECOMPUTE)
    predictors_results[uni.name] = r
    print(f"    hit_rate={r['hit_rate']:.3f}  p@{TOP_K_PRECOMPUTE}={r['precision_at_k']:.3f}  "
          f"mean_lat={r['mean_latency_ms']:.4f}ms")

    # ngram
    ng = NgramPredictor(N_CLUSTERS)
    ng.fit(train_sessions)
    print("  simulating ngram_bi_tri...")
    r = simulate(test_sessions, ng, by_cluster, CACHE_CAPACITY, TOP_K_PRECOMPUTE)
    predictors_results[ng.name] = r
    print(f"    hit_rate={r['hit_rate']:.3f}  p@{TOP_K_PRECOMPUTE}={r['precision_at_k']:.3f}  "
          f"mean_lat={r['mean_latency_ms']:.4f}ms")

    # neural
    neu = NeuralPredictor(N_CLUSTERS, embs, centroids)
    neu.fit(train_sessions)
    print("  simulating neural_meanpool...")
    r = simulate(test_sessions, neu, by_cluster, CACHE_CAPACITY, TOP_K_PRECOMPUTE,
                 use_query_history=True)
    predictors_results[neu.name] = r
    print(f"    hit_rate={r['hit_rate']:.3f}  p@{TOP_K_PRECOMPUTE}={r['precision_at_k']:.3f}  "
          f"mean_lat={r['mean_latency_ms']:.4f}ms")

    print("[step 6/6] writing artifacts...")

    results = {
        "config": {
            "seed": SEED,
            "n_templates": N_TEMPLATES,
            "n_clusters": N_CLUSTERS,
            "n_sessions": N_SESSIONS,
            "avg_session_len": AVG_SESSION_LEN,
            "cache_capacity": CACHE_CAPACITY,
            "top_k_precompute": TOP_K_PRECOMPUTE,
        },
        "predictors": predictors_results,
    }
    # Note: this neural predictor does NOT include the cost of embedding the
    # live query itself at serve time; it reuses the precomputed query embedding
    # cache. So the "neural" latency here is a lower bound.
    results["notes"] = (
        "Neural latency excludes cost of re-embedding the live query. "
        "Treat it as a lower bound on the serving-time cost."
    )

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))

    # pareto plot
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, r in predictors_results.items():
        ax.scatter(r["mean_latency_ms"], r["hit_rate"], s=80, label=name)
        ax.annotate(name, (r["mean_latency_ms"], r["hit_rate"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("mean predictor latency (ms, log scale)")
    ax.set_ylabel(f"cache hit-rate (capacity={CACHE_CAPACITY}, top_k={TOP_K_PRECOMPUTE})")
    ax.set_title("Pre-warm predictor: hit-rate vs latency")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pareto.png", dpi=130)
    plt.close(fig)

    # findings.md auto-draft
    ng_r = predictors_results["ngram_bi_tri"]
    neu_r = predictors_results["neural_meanpool"]
    uni_r = predictors_results["uniform_random"]
    gap = neu_r["hit_rate"] - ng_r["hit_rate"]
    speedup = neu_r["mean_latency_ms"] / max(ng_r["mean_latency_ms"], 1e-6)

    findings = f"""# Findings: n-gram vs neural predictor for cache pre-warming

## Setup
- {N_SESSIONS} synthetic sessions over {N_CLUSTERS} intent clusters, avg length {AVG_SESSION_LEN}.
- Transition matrix is peaky but non-trivial (each cluster has ~3 preferred successors).
- Cache capacity = {CACHE_CAPACITY}, top-k precompute = {TOP_K_PRECOMPUTE}. LRU eviction.
- 50/50 train/test split on sessions. Seed = {SEED}.

## Headline numbers
| predictor | hit-rate | precision@{TOP_K_PRECOMPUTE} | mean lat (ms) | p95 lat (ms) |
|---|---|---|---|---|
| uniform_random | {uni_r['hit_rate']:.3f} | {uni_r['precision_at_k']:.3f} | {uni_r['mean_latency_ms']:.4f} | {uni_r['p95_latency_ms']:.4f} |
| ngram_bi_tri   | {ng_r['hit_rate']:.3f} | {ng_r['precision_at_k']:.3f} | {ng_r['mean_latency_ms']:.4f} | {ng_r['p95_latency_ms']:.4f} |
| neural_meanpool| {neu_r['hit_rate']:.3f} | {neu_r['precision_at_k']:.3f} | {neu_r['mean_latency_ms']:.4f} | {neu_r['p95_latency_ms']:.4f} |

## What this says
- Hit-rate gap (neural − n-gram): **{gap:+.3f}** (positive = neural wins).
- Latency ratio (neural / n-gram): **{speedup:.1f}x**.
- Neural latency here *excludes* the cost of embedding the live query at serve time,
  so in production the gap would be larger still.

## Honest caveats
- Synthetic traces. Real search sessions have heavier tails, abandonment, and
  topic drift mid-session; the n-gram's advantage from structured transitions
  may shrink.
- The neural predictor is deliberately simple (mean-pool + nearest centroid).
  A trained next-item model (e.g. GRU4Rec-style) would likely do better, at
  more cost.
- We score precision over clusters, not individual queries. A finer-grained
  study would re-run at the query level.

## Next
- Replay a real session log (if we can get one) and re-check the gap.
- Try an n-gram over (cluster, query-shape) tuples to add a bit of lexical signal.
- Add the serving-time query embedding cost to the neural number for a fair
  Pareto.
"""
    (OUT_DIR / "findings.md").write_text(findings)
    print(f"  wrote {OUT_DIR}/results.json, pareto.png, findings.md")
    print("done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)