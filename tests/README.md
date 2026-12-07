# Fixtures and future verification

The fixtures contain one invented candidate, not a row copied from upstream. `blind/` is safe example prompt material; `simulated_model/` contains handwritten responses; `evaluation/` is the fictional answer key and expected arithmetic. No real model produced these responses.

The two example commands in the main README were checked during setup. There is no real pipeline test suite yet. When it is implemented, add meaningful checks for:

- Score direction: lower log loss is better; exact ties are not improvements.
- Leakage: allowlisted prompt keys only; no outcomes, proposer, original tree/ID, intended direction, exclusion flags, or outcome disclosures in text; the aggregation call has only the saved ratings and a fixed rubric.
- Parents: resolve `(tree, parent_node)` rather than substituting root; preserve the candidate row's recorded `parent_score` for evaluation.
- Splits: no tree overlaps between pilot/development and test; cross-tree duplicate groups do not cross the boundary.
- Parsing: reject unknown ratings, missing/extra fields, duplicate IDs, non-finite or out-of-range probabilities, and model mismatches; log failed rows rather than silently dropping them.
- Probability model: normalized likelihoods, valid priors/table, hand-computed posterior cases, and identical parameters across model families.
- Evaluation: one-to-one ID joins, matched rows, predetermined ties, scores withheld until predictions are saved, and clear missing-output accounting.

Review near duplicates and text leakage manually as well; an automated key check cannot prove text is blind.
