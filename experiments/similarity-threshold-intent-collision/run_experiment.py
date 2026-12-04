"""Experiment: When does semantic routing confuse different intents?

Quantifies the precision/recall tradeoff of fixed-threshold cosine similarity
routing for a semantic embedding cache. The README claimed 'reset password' vs
'reset settings' sit around 0.89-0.93 cosine in small embedding models -- this
script turns that anecdote into a measured curve over a labeled pair dataset
(Quora Question Pairs via HuggingFace).

Method:
  1. Load ~2k labeled pairs from QQP (duplicate = same intent).
  2. Encode both sides with two small sentence-transformers models.
  3. Sweep cosine thresholds 0.70..0.98 in 0.01 steps.
  4. Compute precision/recall/F1 for 'route to cache' decisions at each
     threshold, and dump the worst false positives (different intent,
     high similarity) for inspection.

Outputs (under experiments/similarity-threshold-intent-collision/):
  - results.json        headline metrics + best thresholds per model
  - threshold_sweep.png P/R/F1 vs threshold, per model
  - false_positives.csv high-similarity different-intent pairs
  - findings.md         will be written by a later step; not here
"""

from __future__ import annotations

import json
import os
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.metrics import precision_recall_fscore_support

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SLUG = "similarity-threshold-intent-collision"
OUT_DIR = Path("experiments") / SLUG
MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-MiniLM-L3-v2",
]
N_PAIRS = 2000
THRESHOLDS = np.round(np.arange(0.70, 0.9801, 0.01), 4)


def load_pairs(n_pairs: int):
    """Load up to n_pairs labeled pairs from QQP. Fall back to 'quora' if needed."""
    print(f"[step 1/4] loading dataset (~{n_pairs} pairs)...")
    try:
        ds = load_dataset("glue", "qqp", split="validation")
        q1 = ds["question1"]
        q2 = ds["question2"]
        labels = ds["label"]  # 1 == duplicate
    except Exception as e:
        print(f"  glue/qqp failed ({e}); trying 'quora'...")
        ds = load_dataset("quora", split="train")
        q1 = [row["questions"]["text"][0] for row in ds]
        q2 = [row["questions"]["text"][1] for row in ds]
        labels = [int(row["is_duplicate"]) for row in ds]

    idxs = list(range(len(q1)))
    random.Random(SEED).shuffle(idxs)
    idxs = idxs[:n_pairs]
    q1 = [q1[i] for i in idxs]
    q2 = [q2[i] for i in idxs]
    y = np.array([labels[i] for i in idxs], dtype=np.int32)
    pos = int(y.sum())
    print(f"  loaded {len(y)} pairs; positives (same intent) = {pos} "
          f"({pos / len(y):.1%})")
    return q1, q2, y


def encode_and_score(model_name: str, q1, q2) -> np.ndarray:
    print(f"[step 2/4] encoding with {model_name}...")
    model = SentenceTransformer(model_name)
    emb1 = model.encode(q1, batch_size=64, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)
    emb2 = model.encode(q2, batch_size=64, show_progress_bar=False,
                        convert_to_numpy=True, normalize_embeddings=True)
    # cosine == dot product on normalized vectors
    sims = np.sum(emb1 * emb2, axis=1).astype(np.float32)
    print(f"  sims range: [{sims.min():.3f}, {sims.max():.3f}], "
          f"mean={sims.mean():.3f}")
    return sims


def sweep(sims: np.ndarray, y: np.ndarray):
    rows = []
    for t in THRESHOLDS:
        pred = (sims >= t).astype(np.int32)
        p, r, f, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0
        )
        # how many false positives at this threshold
        fp = int(((pred == 1) & (y == 0)).sum())
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        rows.append({
            "threshold": float(t),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        })
    return rows


def best_at_precision(rows, min_precision=0.9):
    """Highest-recall threshold that still clears a precision bar."""
    ok = [r for r in rows if r["precision"] >= min_precision]
    if not ok:
        return None
    return max(ok, key=lambda r: r["recall"])


def top_false_positives(q1, q2, sims, y, model_tag, k=25):
    """Different-intent pairs with the highest cosine similarity."""
    mask = y == 0
    if not mask.any():
        return pd.DataFrame()
    idxs = np.where(mask)[0]
    ranked = idxs[np.argsort(-sims[idxs])][:k]
    return pd.DataFrame({
        "model": model_tag,
        "similarity": sims[ranked],
        "question_1": [q1[i] for i in ranked],
        "question_2": [q2[i] for i in ranked],
    })


def plot_sweep(per_model_rows, out_path: Path):
    fig, axes = plt.subplots(1, len(per_model_rows), figsize=(6 * len(per_model_rows), 4),
                             sharey=True)
    if len(per_model_rows) == 1:
        axes = [axes]
    for ax, (name, rows) in zip(axes, per_model_rows.items()):
        ts = [r["threshold"] for r in rows]
        ax.plot(ts, [r["precision"] for r in rows], label="precision", marker=".")
        ax.plot(ts, [r["recall"] for r in rows], label="recall", marker=".")
        ax.plot(ts, [r["f1"] for r in rows], label="F1", marker=".")
        ax.set_xlabel("cosine threshold")
        ax.set_title(name.split("/")[-1])
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("metric")
    fig.suptitle("Semantic-cache routing: P/R/F1 vs cosine threshold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    q1, q2, y = load_pairs(N_PAIRS)

    per_model_rows = {}
    fp_frames = []
    headline = {}

    for model_name in MODELS:
        sims = encode_and_score(model_name, q1, q2)
        rows = sweep(sims, y)
        per_model_rows[model_name] = rows

        best_f1 = max(rows, key=lambda r: r["f1"])
        best_p90 = best_at_precision(rows, 0.9)
        best_p95 = best_at_precision(rows, 0.95)

        # how many "silent collisions" above the anecdotal 0.92 line?
        pred92 = (sims >= 0.92).astype(np.int32)
        collisions_at_92 = int(((pred92 == 1) & (y == 0)).sum())
        total_routed_at_92 = int(pred92.sum())

        headline[model_name] = {
            "best_f1": best_f1,
            "best_threshold_at_p>=0.90": best_p90,
            "best_threshold_at_p>=0.95": best_p95,
            "at_threshold_0.92": {
                "false_positives": collisions_at_92,
                "total_routed": total_routed_at_92,
                "fp_rate_of_routed": (collisions_at_92 / total_routed_at_92
                                      if total_routed_at_92 else None),
            },
        }

        fp_frames.append(top_false_positives(q1, q2, sims, y, model_name, k=25))

    print("[step 3/4] writing artifacts...")
    pd.concat(fp_frames, ignore_index=True).to_csv(
        OUT_DIR / "false_positives.csv", index=False
    )
    plot_sweep(per_model_rows, OUT_DIR / "threshold_sweep.png")

    results = {
        "slug": SLUG,
        "seed": SEED,
        "n_pairs": int(len(y)),
        "n_positive": int(y.sum()),
        "thresholds": [float(t) for t in THRESHOLDS],
        "per_model_sweep": per_model_rows,
        "headline": headline,
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("[step 4/4] summary")
    for m, h in headline.items():
        bf = h["best_f1"]
        p90 = h["best_threshold_at_p>=0.90"]
        print(f"  {m.split('/')[-1]}:")
        print(f"    best F1 = {bf['f1']:.3f} at t={bf['threshold']:.2f} "
              f"(p={bf['precision']:.3f}, r={bf['recall']:.3f})")
        if p90 is None:
            print(f"    NO threshold achieves precision >= 0.90")
        else:
            print(f"    best recall at p>=0.90: r={p90['recall']:.3f} "
                  f"at t={p90['threshold']:.2f}")
        c92 = h["at_threshold_0.92"]
        print(f"    at t=0.92: {c92['false_positives']} FPs out of "
              f"{c92['total_routed']} routed "
              f"({(c92['fp_rate_of_routed'] or 0):.1%} silent collisions)")
    print(f"done. artifacts in {OUT_DIR}/")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
```