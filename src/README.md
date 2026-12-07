# Starter source folder

No real-data or API pipeline is implemented. The only runnable code is the fictional example under `examples/`.

After the walkthrough, build these stages in order:

1. A preparation stage reads the pinned JSONL as data, resolves actual parents, reviews text for leaks, and creates opaque IDs. It writes separate blind inputs, private ID/tree bookkeeping, and an evaluation answer key. Never serialize an entire source row into a prompt.
2. A split stage reserves entire trees for development or evaluation. Group near duplicates across trees if necessary; freeze the manifest before prediction. Do not use labels to choose a favorable split.
3. A model runner makes two fresh calls per model/candidate: structured ratings, then same-model probability using only those saved ratings. Validate outputs and log failures, exact provider/model/settings, tokens, and cost without credentials. No silent fallback.
4. One shared frozen Bayesian rule independently consumes the exact saved ratings. Save all predictions before any outcome join.
5. An evaluation stage alone reads the answer key and joins by opaque candidate ID. Report Brier score, descriptive top-three gains/regret, exclusions, failures, and matched/common-row coverage per model.

The three-tree sample size, parent-score discrepancy, original-ID identity leak, and exclusion policy need review before those stages are built. See `docs/source_schema.md`.
