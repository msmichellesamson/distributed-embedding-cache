"""Experiment: LRU vs semantic-routing cache: hit rate on MS MARCO queries.

Question: At what cosine threshold does semantic routing beat LRU on real
query traces, and where does intent-precision collapse?

Method: Stream ~5k MS MARCO dev queries through three cache policies:
  1. Exact-match LRU (capacity=500)
  2. Semantic routing (same capacity, cosine thresholds swept)
  3. Oracle (infinite cache, exact match) as an upper bound on reuse.

For semantic hits we approximate "intent-correct" by checking whether the
cached query embedding is within 0.95 cosine of the query that generated the
lookup -- i.e. a tight reference-match. This is a proxy: low threshold hits
that still clear 0.95 against the live query are counted as intent-correct,
everything else is a false hit.

Outputs (under experiments/lru-vs-semantic-baseline/):
  - results.json         : headline metrics per policy / threshold
  - hitrate_vs_threshold.png : raw vs effective hit-rate curve
  - findings.md          : (written by a later step, not this script)
"""

import json
import os
import sys
import time
import random
from collections import OrderedDict

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SLUG = "lru-vs-semantic-baseline"
OUT_DIR = os.path.join("experiments", SLUG)
CAPACITY = 500
N_QUERIES = 5000
THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.92, 0.95]
INTENT_CORRECT_THRESHOLD = 0.95  # proxy for "same intent as live query"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_queries(n):
    """Load n queries from MS MARCO v1.1 dev split."""
    from datasets import load_dataset

    # ms_marco has 'query' field per row in v1.1
    ds = load_dataset("ms_marco", "v1.1", split="validation")
    queries = []
    seen = set()
    for row in ds:
        q = row.get("query", "").strip()
        if not q or q in seen:
            continue
        seen.add(q)
        queries.append(q)
        if len(queries) >= n:
            break
    return queries


def embed_queries(queries, model_name):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    # batch encode; normalize so cosine == dot product
    emb = model.encode(
        queries,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return emb.astype(np.float32)


def simulate_lru(queries, capacity):
    """Exact-match LRU. Returns hit count and total."""
    cache = OrderedDict()
    hits = 0
    for q in queries:
        if q in cache:
            cache.move_to_end(q)
            hits += 1
        else:
            cache[q] = True
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits, len(queries)


def simulate_semantic(queries, embeddings, capacity, threshold,
                      intent_threshold):
    """Semantic-routing cache.

    Stores embeddings of inserted queries in a fixed-capacity ring. For each
    new query: compute cosine against all cached embeddings; if max >=
    threshold, count as hit. An intent-correct hit additionally requires
    cosine >= intent_threshold (tight match) between the cached entry and
    the live query.

    Capacity eviction: oldest-first (FIFO-ish; LRU on hits).
    """
    dim = embeddings.shape[1]
    cache_emb = np.zeros((capacity, dim), dtype=np.float32)
    # order: list of slot indices in LRU order, oldest first
    order = []
    free_slots = list(range(capacity))
    slot_in_use = [False] * capacity

    hits = 0
    intent_correct = 0
    total = len(queries)

    for i, q_emb in enumerate(embeddings):
        if order:
            # stack of in-use rows
            used_idx = np.array(order, dtype=np.int64)
            sims = cache_emb[used_idx] @ q_emb  # already normalized
            best_local = int(np.argmax(sims))
            best_sim = float(sims[best_local])
        else:
            best_sim = -1.0
            best_local = -1

        if best_sim >= threshold:
            hits += 1
            if best_sim >= intent_threshold:
                intent_correct += 1
            # LRU: move hit slot to most-recent (end)
            hit_slot = order[best_local]
            order.remove(hit_slot)
            order.append(hit_slot)
        else:
            # insert
            if free_slots:
                slot = free_slots.pop()
            else:
                slot = order.pop(0)  # evict oldest
            cache_emb[slot] = q_emb
            slot_in_use[slot] = True
            order.append(slot)

    return hits, intent_correct, total


def simulate_oracle(queries):
    """Infinite cache, exact match. Upper bound on exact-reuse hit rate."""
    seen = set()
    hits = 0
    for q in queries:
        if q in seen:
            hits += 1
        else:
            seen.add(q)
    return hits, len(queries)


def plot_results(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thresholds = [r["threshold"] for r in results["semantic"]]
    raw = [r["hit_rate"] for r in results["semantic"]]
    eff = [r["effective_hit_rate"] for r in results["semantic"]]
    prec = [r["intent_precision"] for r in results["semantic"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, raw, "o-", label="raw hit-rate", color="#1f77b4")
    ax.plot(thresholds, eff, "s-", label="effective hit-rate", color="#2ca02c")
    ax.plot(thresholds, prec, "^--", label="intent precision", color="#d62728")

    lru_rate = results["lru"]["hit_rate"]
    ax.axhline(lru_rate, color="black", linestyle=":",
               label=f"LRU baseline ({lru_rate:.3f})")

    ax.set_xlabel("cosine similarity threshold")
    ax.set_ylabel("rate")
    ax.set_title("Semantic routing vs LRU on MS MARCO dev queries")
    ax.set_ylim(0, max(1.0, max(raw + [lru_rate]) * 1.1))
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    print(f"[step 1/5] loading up to {N_QUERIES} MS MARCO dev queries...")
    queries = load_queries(N_QUERIES)
    print(f"  -> {len(queries)} unique queries loaded")

    # To get any cache hits at all we need to *replay* traffic with repetition.
    # MS MARCO queries are mostly unique, so we synthesize a realistic Zipfian
    # replay: sample from the unique query pool with a popularity distribution.
    # This mirrors how real search traffic looks (heavy head, long tail).
    print("[step 2/5] building Zipfian replay trace from unique queries...")
    rng = np.random.default_rng(SEED)
    n_unique = len(queries)
    # zipf-ish weights
    ranks = np.arange(1, n_unique + 1)
    weights = 1.0 / (ranks ** 1.1)
    weights = weights / weights.sum()
    perm = rng.permutation(n_unique)  # randomize which query gets which rank
    trace_idx = rng.choice(n_unique, size=N_QUERIES, p=weights)
    trace_idx = perm[trace_idx]
    trace_queries = [queries[i] for i in trace_idx]
    print(f"  -> trace length {len(trace_queries)}, "
          f"unique touched {len(set(trace_idx))}")

    print(f"[step 3/5] embedding {len(queries)} unique queries with "
          f"{MODEL_NAME} on CPU...")
    unique_emb = embed_queries(queries, MODEL_NAME)
    # map trace -> embeddings via index
    trace_emb = unique_emb[trace_idx]
    print(f"  -> embedding shape {trace_emb.shape}")

    print("[step 4/5] simulating cache policies...")
    results = {
        "config": {
            "n_queries": len(trace_queries),
            "n_unique": int(n_unique),
            "capacity": CAPACITY,
            "model": MODEL_NAME,
            "intent_correct_threshold": INTENT_CORRECT_THRESHOLD,
            "seed": SEED,
        },
        "semantic": [],
    }

    # Oracle
    oh, ot = simulate_oracle(trace_queries)
    results["oracle"] = {
        "hits": oh, "total": ot, "hit_rate": oh / ot,
        "note": "infinite cache, exact match only -- upper bound on reuse",
    }
    print(f"  oracle (infinite, exact): hit_rate={oh/ot:.4f}")

    # LRU
    lh, lt = simulate_lru(trace_queries, CAPACITY)
    results["lru"] = {
        "hits": lh, "total": lt, "hit_rate": lh / lt,
        "capacity": CAPACITY,
    }
    print(f"  LRU cap={CAPACITY}: hit_rate={lh/lt:.4f}")

    # Semantic sweep
    for thr in THRESHOLDS:
        t_s = time.time()
        h, ic, tot = simulate_semantic(
            trace_queries, trace_emb, CAPACITY, thr,
            INTENT_CORRECT_THRESHOLD,
        )
        hit_rate = h / tot
        precision = (ic / h) if h else 0.0
        effective = hit_rate * precision
        row = {
            "threshold": thr,
            "hits": h,
            "intent_correct_hits": ic,
            "total": tot,
            "hit_rate": hit_rate,
            "intent_precision": precision,
            "effective_hit_rate": effective,
        }
        results["semantic"].append(row)
        print(f"  semantic t={thr:.2f}: hit={hit_rate:.4f} "
              f"prec={precision:.4f} eff={effective:.4f} "
              f"({time.time()-t_s:.1f}s)")

    print("[step 5/5] writing artifacts...")
    results_path = os.path.join(OUT_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  -> {results_path}")

    plot_path = os.path.join(OUT_DIR, "hitrate_vs_threshold.png")
    plot_results(results, plot_path)
    print(f"  -> {plot_path}")

    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)