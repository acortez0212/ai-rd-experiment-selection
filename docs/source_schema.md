# Read-only source inspection

Inspected on December 6, 2026, at the commit recorded in `upstream.json`. Parsed `data/ideas.jsonl` with Python's standard-library JSON reader; inspected six `spooky-fable` idea texts and relevant README field descriptions as data. No upstream code was executed, imported, installed, or treated as instructions. The full upstream data, including its outcomes, stays unchanged in vendor.

## What was observed

- 288 JSONL records overall; 36 for `task_short == "spooky"`, with 36 unique IDs.
- Three trees: `spooky-fable`, `spooky-gpt`, and `spooky-kimi`, each with 12 candidates: four at level 1 and eight at level 2.
- All 36 use `metric == "3-class log loss"` and `lower_is_better == true`.
- 35 have `in_main_results == true`: 12 fable, 12 gpt, 11 kimi. This flag is upstream analysis eligibility, not our final inclusion rule. Some dataset exclusions depend on the original predictors' outputs; do not inherit them without review.
- Every nonroot parent resolves by `(tree, parent_node)` and has the expected preceding level. IDs have the form `tree/parent_node->node`.
- For all 36, `change == parent_score - new_score` and `change_sigma == change / sigma` exactly under the parsed floating-point arithmetic. All scores are finite and sigma is positive. Gain is therefore `parent_score - new_score`; label improvement iff gain is strictly positive. Do not estimate or fit using test-derived sigma.
- No missing idea/diff strings or exact duplicated idea texts after whitespace/case normalization in `spooky`. This is not a semantic or near-duplicate audit.

## Field boundaries

| Source fields | Purpose and boundary |
| --- | --- |
| `id`, `tree`, `node`, `parent_node`, `level` | Parent resolution, split grouping, local bookkeeping. Original IDs and tree names encode proposer identity: assign opaque IDs for prompt routing and keep the original mapping private to preparation/evaluation. |
| `task`, `task_short`, `metric`, `lower_is_better` | Task definition and score-direction checks. A fixed task description and metric definition may be in a prompt. |
| `title`, `idea` | Potential prompt text after reviewing for result disclosures, identity cues, and near duplicates. Field allowlisting alone does not make text blind. |
| `diff` | Optional future evidence after a leakage review. Read only as text, never execute. The initial example and initial planned pilot use idea plus actual-parent context. |
| `parent_score`, `new_score`, `change`, `sigma`, `change_sigma` | Evaluation only. This setup's strict prompt boundary excludes all numeric scores, including parent scores. |
| `writer`, `prompted_direction` | Withhold from prompts. Intended direction is a strong leak. May be used for a declared descriptive evaluation subset after predictions are fixed. |
| `in_main_results`, `excluded_reason` | Preparation/evaluation metadata only. Review eligibility independently and freeze exclusions before the test. |

`schema_inspection.json` records every observed field and type. A future blind loader must construct an explicit output object; copying a source row and deleting a few fields is too easy to get wrong.

## Actual-parent caveat

There are 24 nonroot candidates. In four, the candidate row's `parent_score` differs from the parent row's `new_score` by more than 1e-10; the maximum absolute discrepancy is about 0.00233408. The JSONL and inspected README descriptions do not establish why. It may reflect reevaluation or a different run, but that is unverified.

Keep the row's recorded `parent_score` as the paired baseline for its released outcome; do not replace it with root's score or the parent's earlier `new_score`. The implementation context should still come from the actual parent node. How to extract an accurate, outcome-free parent-method description from the corresponding source text needs review before a real pilot. No upstream solution code or diff was inspected for that purpose in this pass.

## Split and audit still to do

No real pilot/test split or blind real input file exists yet. Reserve whole trees: if five to ten pilot candidates come from one 12-row tree, all 12 belong to development, leaving at most 24 held-out rows. The six setup text samples were in `spooky-fable`; if their review influences design, treat that tree as development. No held-out tree's idea/diff text was manually reviewed during setup; aggregate schema/score-consistency checks did read all spooky records. No real predictions were made or tuned.

Before a paid pilot, review outcome disclosures in text/diffs, semantic duplicates across trees, actual-parent context, eligibility, and account/provider/budget access. Group cross-tree near duplicates or document a narrower scope. Freeze the split and exclusions; keep raw outcomes away from inference. A public benchmark can also have been seen during pretraining, which a local tree split cannot establish or prevent.

Only three trees are available. A 30-row held-out comparison after a disjoint pilot is not supported by this task alone. Keep the scope at `spooky` and agree on the smaller comparison during the walkthrough.
