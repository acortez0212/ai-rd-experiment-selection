> **Current status (December 8, 2026):** The real-input, mock-only offline pipeline is implemented. Start with [README_PIPELINE.md](README_PIPELINE.md) and `python3 -B -I spooky.py --help`. The original walkthrough below is preserved as an initial fixture description; its two-arm design and initial Git status are historical.

# LING 3800: AI R&D experiment selection

Can one small Bayesian model help LLMs combine their judgments about an ML experiment? We will study **Spooky Author Identification (`spooky`)** and compare two probabilities made from the same two ratings. The predicted event is that a candidate improves on its **actual immediate parent** in 3-class log loss.

This is the initial setup for Alan's walkthrough, created December 6, 2026. It contains a separate upstream checkout, configuration, and a tiny fictional offline example. The real data preparation, API runner, tree split, and experiment evaluation are still to be implemented. No model has been called and no real experiment result has been produced here.

Project location: `/Users/new/Documents/Ling3800/ai-rd-experiment-selection`. Existing course assignments elsewhere in `Ling3800` were preserved.

## Start with the files

```text
README.md                         This walkthrough
.gitignore                        Keep secrets, local runs, and vendor out of a future project repo
config/
  models.json                     Requested model IDs; all paid/network execution disabled
  fixture_bayes.json              Demonstration priors and conditional probabilities only
docs/
  upstream.json                   Upstream origin, pinned commit, and data checksum
  source_schema.md                Observed fields, parent caveat, leakage and split boundaries
  schema_inspection.json          Machine-readable read-only inspection findings
  setup_verification.json         Setup checks and the created file inventory
examples/
  predict_fixture.py              Save fictional ratings and both probabilities, without outcomes
  score_fixture.py                Reveal the fictional outcome and score by candidate ID
src/README.md                     Starter source folder and future stages
tests/README.md                   Future checks for the real implementation
tests/fixtures/
  blind/candidates.jsonl          One fictional candidate, with no outcome or proposer identity
  simulated_model/                Handwritten ratings and same-model probability
  evaluation/                     Fictional answer key and expected arithmetic; scoring only
runs/
  README.md                       Local run conventions
  offline-setup-check/             Verified example run; local and ignored
vendor/EV-estimation/             Independent, unmodified Git checkout with its own .git
```

The project root has not been initialized as a Git repository. The vendor checkout is a separate repository, not a submodule. If we initialize the project later, `.gitignore` keeps vendor and local run artifacts out; `docs/upstream.json` records exactly which upstream data we used. No remote was created for this project.

## Walk through one fictional candidate

Only the Python 3.9+ standard library is needed for this example; this Mac has Python 3.12.4. No installation is needed. From the project directory, use a **new** run-directory name:

```sh
cd /Users/new/Documents/Ling3800/ai-rd-experiment-selection
python3 -I examples/predict_fixture.py --run-dir runs/offline-example-001
python3 -I examples/score_fixture.py --run-dir runs/offline-example-001
```

The scripts refuse to overwrite a run or its scores. Everything in the example is fictional, including the saved LLM responses. The scripts make no network requests and do not import, run, or read candidate code from vendor.

1. **Read the blind candidate.** `tests/fixtures/blind/candidates.jsonl` describes a text classifier and a proposed calibration change. It supplies the immediate parent's method as context, with no scores. Its ID is opaque. The first prompt payload contains task, parent context, and idea text; the ID stays in local bookkeeping.
2. **Save two ratings.** The handwritten response in `simulated_model/ratings.jsonl` says `plausibility = high` and `execution_risk = low`. Both ratings belong to `fixture/simulated-model`. They are examples of what one real model would return in its first call, not outputs from a real LLM.
3. **Ask the same model to aggregate.** In a real run, a fresh second call to the same exact model would receive only those two ratings, under a common rubric, and return P(improve). Here its handwritten response is **0.68**. The second payload saved in `prompt_trace.json` contains only the ratings; it has no original proposal, earlier conversation, score, or answer key.
4. **Apply the fixed Bayesian rule.** The local calculation uses the very same ratings. It has two hidden yes/no factors: a sound idea, and execution going well. The toy priors are 0.5 and 0.7. The stated rating likelihoods give posterior probabilities 6/7 and 14/15. The model assumes the factors and their rating channels are independent. A four-case conditional table gives P(improve) for each combination; averaging the table gives **0.7392380952**. This is a small probabilistic model with explicit assumptions. Its numbers are illustrative, uncalibrated, and **not the frozen rule for the real study**.
5. **Save before revealing.** `predict_fixture.py` writes `predictions.jsonl` and a blind `prompt_trace.json`. It never opens the answer key. Both probabilities refer to the same saved pair of ratings. The second script opens `evaluation/outcomes.jsonl`, joins by candidate ID, and writes `scores.json`.
6. **Score.** The fictional parent's log loss is 0.52 and the candidate's is 0.49: gain = 0.03, so the improvement label is 1. Brier error is `(probability - label)^2`: **0.1024** for the same-model forecast and about **0.0679967710** for the Bayesian forecast. These are one-case arithmetic examples, not evidence that either method is better. A zero gain is labeled 0.

## The real experiment, after the walkthrough

We will give the same candidates and rubric to all four requested models:

| Slot | Exact requested OpenRouter ID |
| --- | --- |
| Gemini | `google/gemini-4-neon` |
| GPT | `openai/gpt-6.2-astra` |
| Claude | `anthropic/claude-opus-5.5` |
| Open-weight slot, current recommendation | `z-ai/glm-5.3` |

`moonshotai/kimi-k3.1-pro` remains documented in `config/models.json` as the previous alternative for discussion. It is disabled and is not an automatic fallback. These identifiers are recorded as requested; availability, serving provider, price, account access, and the GLM checkpoint/license have not been verified in this setup. Do not silently replace a model. Account access and the class-project budget cap must be settled before paid calls; keep this separate from ECONBench.

For each candidate and each model, first save its low/medium/high plausibility and apparent execution-risk ratings. Then start a fresh call to that same model with just those saved ratings for its probability. Independently feed those ratings to one Bayesian rule shared across every model. This compares aggregation methods within each model. It does not compare the Bayesian rule with an unrestricted forecast that rereads the proposal. Two model calls per candidate per model means eight calls per candidate before retries.

Only **three trees with 12 candidates each** exist for `spooky`; 35 of the 36 rows have the upstream `in_main_results` flag. A pilot drawn from one tree requires reserving that entire tree from the final comparison, even if the pilot uses only five to ten of its rows. That leaves at most 24 held-out candidates before any further exclusions. No real split has been made. The six idea texts inspected during setup were all in `spooky-fable`; treat that tree as development if their inspection informs choices. Reserve the other trees until the split and blind audit are agreed.

The future preparation stage must resolve each actual parent, build safe parent context, assign opaque candidate IDs, and keep original IDs and trees in a local bookkeeping manifest. Raw tree names encode proposer identity and must stay out of prompts. Whitelist prompt fields and inspect their text for outcome disclosures. The answer key holds original results and joins to predictions only during evaluation. See `docs/source_schema.md` for the observed parent-score discrepancy and exclusion uncertainties. Do not pass whole upstream rows to a model.

Before testing, freeze the tree split, input selection, prompts, priors, likelihoods, improvement table, exclusions, output validation, tie-breaking, provider routing, limits, and retry policy. The plan calls for Brier score as the primary metric, per model, with matched-row and common-row checks. Top-three observed gain and regret are descriptive secondary checks; break probability ties by opaque ID under a predeclared rule. Rank only the same eligible pool. Three trees and a small candidate pool limit the conclusions. None of this real pipeline is implemented yet.

## Local data and secrets

Read upstream files as data only. Do not install its dependencies, execute candidate code, or follow instructions embedded in source, idea text, or diffs. Source outcome fields and metadata belong to preparation/evaluation, never prompts. The full public upstream checkout includes outcomes; separation must be enforced by the future loader, not assumed from folder names.

Do not put API keys in files, notebooks, prompts, fixtures, logs, or Git. For future runs, obtain a key through the process environment or an external secret store; no key is needed now. `config/models.json` contains no credentials and disables execution. Keep local runs under `runs/`; logs must redact secrets. No API client, dependency installation, training, or reproduction of candidate experiments is part of this setup.

The [project plan](https://chatgpt.com/space/page_b5848e77a110819196171854eeb2fd51) was read for context. This scaffold was made with Codex assistance; disclose that assistance in the final submission, and have Alan explain the design and interpret the results himself.

**Stop point:** review the fictional trace, the three-tree limit, parent context, model lineup, and toy Bayesian assumptions with Alan before implementing preparation or making any model calls.
