# When does semantic routing confuse different intents? (work in progress)

**Question.** At what cosine similarity threshold does semantic cache routing start returning embeddings for queries with different underlying intents?

**Status.** Script ran but did not finish cleanly: exit 1 (0.0s).

**What was tried.** Build a labeled pair dataset from MS MARCO / Quora Question Pairs (both on HuggingFace, small subsets, ~2000 pairs) where labels indicate same-intent vs different-intent. Encode with two small sentence-transformers models (all-MiniLM-L6-v2, paraphrase-MiniLM-L3-v2). Sweep cosine thresholds from 0.70 to 0.98 in 0.01 steps, computing precision/recall/F1 for 'route to cached result' decisions. Report confusion-pair examples near the decision boundary (the false-positive cases are the ones that would silently return wrong embeddings in production).

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.

```
File "/tmp/portfolio-agent/distributed-embedding-cache/experiments/similarity-threshold-intent-collision/run_experiment.py", line 247
    ```
    ^
SyntaxError: invalid syntax
```
