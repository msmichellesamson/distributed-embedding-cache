# LRU vs semantic-routing cache: hit rate on MS MARCO queries (work in progress)

**Question.** At what similarity threshold does semantic-routing beat LRU on real query traces, and where does it start returning wrong-intent hits?

**Status.** Script ran but did not finish cleanly: exit None (0.0s).

**What was tried.** Load ~5k queries from the MS MARCO dev set (via HuggingFace datasets, capped). Embed with sentence-transformers/all-MiniLM-L6-v2 on CPU. Simulate a streaming cache of fixed capacity (e.g. 500 entries) under three policies: (1) exact-match LRU, (2) semantic routing with cosine thresholds swept over {0.80, 0.85, 0.88, 0.90, 0.92, 0.95}, (3) oracle (infinite cache). For semantic hits, judge 'intent-correct' by checking whether the cached query shares the MS MARCO query_id cluster / passage relevance — approximate by cosine>0.95 with a held-out reference embedding. Report hit-rate, intent-precision, and effective hit-rate (hit_rate * precision) per threshold.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.
