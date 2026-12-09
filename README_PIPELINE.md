# Offline Spooky pipeline — December 8, 2026

The local pipeline now prepares the real Spooky input pool and runs all three arms with deterministic mock/injectable responses. It is an engineering implementation, **not a real-model benchmark**. All four requested IDs remain unchanged and disabled in `config/models.json`; there is no network transport or API client. The bounded JSON language, trusted exact interpreter, and previous fictional examples remain unchanged.

## Reproduce from the actual checkout

```sh
cd /Users/new/Documents/Ling3800/ai-rd-experiment-selection
python3 -B -I -m unittest discover -s tests -p 'test_*.py' -v
python3 -B -I spooky.py prepare --out runs/prepared-example
python3 -B -I spooky.py run --prepared runs/prepared-example --out runs/mock-example --limit 5
python3 -B -I spooky.py synthetic-outcomes --run runs/mock-example --out runs/mock-example/synthetic-outcomes.json
python3 -B -I spooky.py score --run runs/mock-example --outcomes runs/mock-example/synthetic-outcomes.json --out runs/mock-example/scores.synthetic.json
```

Use new output names: commands refuse to overwrite existing outputs. Reuse a prepared directory for identical opaque IDs and candidate selection. A new preparation uses a new private salt; it retains that salt in the private index for reproducibility. The verified installation uses `runs/pipeline-prepared-2026-12-08/` and `runs/pipeline-mock-2026-12-08/`. Only Python's existing standard library is required.

## Real inputs, blind preparation

`src/spooky_data.py` reads the pinned JSONL as data. Its lexical projector skips unselected values **before** JSON deserialization; score and intended-direction values are never loaded during preparation. Reading/hashing the source bytes is necessary, but outcome values are not parsed, inspected, used for design or printed. Source checksum is checked before and after parsing.

Fable is the development tree; GPT and Kimi are the holdout trees. The manifest freezes this whole-tree split, input hashes, source checksum, parent-source hashes and counts. Original IDs/tree names remain in a separate label-free private index; model-facing records have salted opaque IDs and an explicit allowlisted payload. Model input does not contain the ID index, source paths, scores, intended direction, released eligibility flags or original proposer identity.

Each depth-2 candidate resolves `(tree, parent_node)` to its actual preceding node. Parent context is the **exact immediate parent's training script, treated as inert text**, with identity strings masked. It is never executed, installed, imported, or treated as instructions. Missing/unsafe parent source quarantines the candidate; the root is never silently substituted. This is idea plus parent-code context, not the candidate implementation diff. Review its token cost and suitability before real calls.

The leakage report contains opaque IDs, replacement counts and reason codes, not flagged text or result values. Known identity strings are masked. Potential measured results, outcome/intent field references, explicit intended-direction language and exact idea duplicates crossing the split quarantine the affected rows. This scan is conservative and cannot prove that natural-language evidence is blind. Human development review and semantic duplicate review remain prerequisites for real runs. No released `in_main_results` exclusion is inherited automatically; the study's cohort and exclusions must be declared before holdout.

Prepared files:

- `manifest.json`: whole-tree grouping, counts and hashes; no outcomes.
- `development.inputs.jsonl`, `holdout.inputs.jsonl`: eligible blind inputs.
- `private_index.json`: opaque/source ID mapping, actual parents and grouping; no outcomes or intended direction.
- `leakage_report.json`: redaction/quarantine findings without text snippets.

The pinned release currently yields 12 development and 24 holdout candidates, with 24 nonroot joins. The previous four paired-parent-score discrepancies remain a source-provenance caveat; preparation does not reread those numerical differences. Evaluation uses each row's recorded paired baseline rather than replacing it with its parent's earlier result.

## Three arms and shared information

`src/spooky_runner.py` supplies an injectable `MockProvider` interface. The CLI permits only mock mode and development input. Requested model IDs label the experimental slots; `served_model_id` is null, provider/version are explicitly local-mock, and API-call count is zero. The four slots are not four actual model responses or independent replications.

1. Each slot authors one reusable Spooky JSON program before its candidate calls. It receives the common task/rubric/language contract and prior-information policy, with no candidate or outcome. The first program covering all nine rating pairs is frozen to disk. At most one validator-only repair is allowed for malformed schema or impossible evidence. Valid flat/nonmonotone programs are retained. Exhausting authorship leaves B explicitly failed; C never substitutes for B.
2. A fresh direct request and a fresh rating request receive exactly the same blind candidate and immediate-parent payload, with no reference probability. Histories are empty and each provider receives a separate copy. A does not see the saved ratings or B/C predictions.
3. The rating response is validated and **persisted before inference**. Both B and C condition on that exact saved record. C uses the approved a priori v1 baseline in `config/arm_c_baseline_v1.json` (`P(sound)=0.50`, `P(execution_ok)=0.70`, symmetric `0.60/0.30/0.10` rating likelihoods, and `0.70/0.10/0.15/0.05` improvement table; implied prior `8/25 = 0.320`), evaluated by the same exact interpreter. B/C therefore compares authored graph and CPT design under identical compressed evidence; A is the end-to-end benchmark, not a matched-information aggregation control.

The explicit policy in `config/offline_protocol.json` supplies **no empirical base rate, labeled examples or reference probability to any arm**. An earlier version told every arm C's built-in prior; that was removed so A and B form their own starting belief while C's prior stays inside C's own frozen formula. `config/fixture_bayes.json` is preserved unchanged for the historical fixture examples and unit tests.

Runtime audit guards block sockets and subprocesses. Mock prediction also has an explicit read allowlist: its development inputs, manifest, trusted code/configuration and authored fixture only, plus its newly created artifacts. It cannot read holdout input, the private index, vendor, answer keys or expected test answers. `requests.jsonl` logs the actual development-only input envelopes; it is local and ignored by Git. No credentials or environment keys are read.

Run outputs include saved ratings, per-model authored freeze receipts, shared baseline receipt, request envelopes, predictions with exact probabilities and inference traces, and a run manifest hashing the sources and artifacts. These checksums detect drift; they do not authenticate authorship or freeze hosted model weights. Real model revision/provider/token/cost logging still needs a separately authorized transport.

## Evaluation-only outcomes and selection

`synthetic-outcomes` creates an obviously synthetic answer key solely for engineering tests. It never reads vendor or real outcomes. `score` verifies frozen artifacts, joins by opaque candidate ID, and labels improvement from **paired parent log loss minus candidate log loss > 0**; exact ties are label zero. Missing or duplicate predictions/outcomes are errors; failures must be explicit records.

`src/spooky_eval.py` reports:

- Brier scores for each model and arm, using exact rational arithmetic before display.
- Full-pool validity/failure counts, per-model rows matched across all arms, and a common all-model/all-arm pool. Own-coverage scores are separate from fair matched-pool comparisons.
- All nine rating-bucket occupancy counts, merged exact-probability tie groups, distinct values, cutoff-tie size and slots.
- Exact tie-averaged best observed gain among the top three and regret against the best gain in that same pool. It uniformly averages boundary-tie subsets, using a combinatorial maximum-distribution formula. Tests compare it with brute-force subset enumeration on 160 deterministic synthetic cases, including negative gains and ties. The same rule applies to A, B and C.
- A descriptive, evaluation-only `prompted_direction == improve` subset. Intended direction is never supplied to preparation or prediction.

Brier measures forecasting of **any improvement**, while top-three regret measures selection using **gain magnitude**. Good performance on one does not guarantee the other. The synthetic/mock scorer output is marked `scientific_results: false` and must not be presented as model performance.

A separate, deliberately named `export-development-outcomes` command can extract **only selected development rows** for later evaluation, after validating saved prediction artifacts. It projects each row's own `parent_score`, `new_score` and intended direction; it never substitutes the parent row's `new_score`. It is not invoked in the dry run. For example, after agreeing to inspect real development outcomes:

```sh
python3 -B -I spooky.py export-development-outcomes --prepared runs/prepared-example --run runs/mock-example --out runs/mock-example/development-outcomes.eval-only.json
```

Holdout outcome export/scoring is intentionally unavailable for mock runs. Building the later real frozen-prediction runner and its complete-pool reveal gate is still required; this implementation does not claim a completed held-out benchmark.

## Before a paid pilot

Finalized study decisions (recorded in `config/offline_protocol.json`, `config/models.json`, and `config/arm_c_baseline_v1.json`):

- **Primary evaluation cohort:** all 24 holdout candidates (`spooky-gpt` + `spooky-kimi`), with `spooky-fable` (12) as the development pilot split.
- **Parent context:** full immediate-parent `train.py` as inert plain text, with no candidate implementation diff.
- **Arm C baseline:** `config/arm_c_baseline_v1.json` (implied prior `8/25 = 0.320`), chosen a priori without inspecting outcomes.
- **Models & settings:** `google/gemini-4-neon`, `openai/gpt-6.2-sol`, `anthropic/claude-opus-5.5`, `z-ai/glm-5.3` at `reasoning_effort: "high"`, `temperature: null` (omitted), `max_tokens: 16384`.
- **Budget & caching:** hard budget cap of $30 (`budget_cap_usd: 30`), prompt caching disabled (`prompt_caching_enabled: false`).
- **Outcome reveal policy (5B):** `spooky-fable` may inspect development outcomes during the real dev pilot (making `spooky-fable` strictly development, not an untouched headline cohort), while all 24 holdout outcomes remain strictly sealed until the complete `4 models x 24 candidates x 3 arms` holdout prediction grid is frozen and verified.

Still remaining before paid calls:

1. Run `python3 -B -I spooky.py check-models` (a read-only `$0` OpenRouter catalog check) to verify availability and live pricing for the four confirmed models.
2. Perform a final review of the blind inputs and frozen prompts in `config/prompts_v1.json`.
3. When ready to run the dev pilot on `spooky-fable`, set `OPENROUTER_API_KEY` in the process environment, enable the four models and `network_execution_enabled` / `paid_calls_authorized` / `request_limit` in `config/models.json`, and run:
   - `python3 -B -I spooky.py run-live --prepared runs/<prepared> --out runs/<dev-pilot> --split development --limit 5`
   - `python3 -B -I spooky.py export-development-outcomes --prepared runs/<prepared> --run runs/<dev-pilot> --out runs/<dev-pilot>/dev-outcomes.json`
   - `python3 -B -I spooky.py score --run runs/<dev-pilot> --outcomes runs/<dev-pilot>/dev-outcomes.json --out runs/<dev-pilot>/scores.json`
   - `python3 -B -I spooky.py report --run runs/<dev-pilot> --scores runs/<dev-pilot>/scores.json --out runs/<dev-pilot>/report.md`
4. After freezing everything for the final primary evaluation, run the complete 24-candidate holdout (`--split holdout`, no `--limit`), reveal via `export-holdout-outcomes`, score, and generate `report.md`.

All four real models remain disabled in `config/models.json` (`network_execution_enabled: false`, `paid_calls_authorized: false`, `request_limit: 0`) and zero paid calls have been made.

No pulls, pushes, installs, training or upstream/model-authored code execution are part of this pipeline. Program specifications are strict data interpreted by trusted code. The existing fixtures and `README_THREE_ARMS.md` remain available as historical demonstrations; this README and `config/offline_protocol.json` define the current offline pipeline and supersede the older opaque-ID tie-break policy.
