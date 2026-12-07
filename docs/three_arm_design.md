# Three-arm inference design, version 1

## Research comparison and authorship unit

Each exact model/version authors **one reusable Spooky program before holdout**, not one program per candidate. Use the common task/event definition, the frozen two-rating rubric, a development-only parent-method description, and the same language contract for authorship. For this initial protocol, supply no labeled examples to authorship and no holdout proposals or labels. The two ratings are `plausibility` and `execution_risk`, each exactly `low`, `medium`, or `high`. Apparent execution risk describes the proposal; it does not certify unseen implementation code.

For each candidate, A sees the blind proposal and actual-parent context and returns a direct P(improve) in a fresh call. A sees neither the ratings nor the program's probability. A second fresh call obtains the ratings once; B and C consume that same saved record. B runs that model's frozen authored program; C runs the shared fixed baseline. Both use the identical inference implementation.

B/C compares the author's graph **and** CPT design with our fixed design under the same compressed evidence. It does not separate graph effects from parameter effects, establish a benefit of a software framework, or compare equivalent authored/human expertise. A versus B/C is the end-to-end benchmark with different evidence representations and computation. Report two per-candidate calls plus amortized program-authorship cost, errors, tokens and any repair separately; the local inference adds no calls. The per-model cases are shared, not independent replications.

## The bounded probabilistic language

This is a finite declarative probabilistic-programming language, implemented by trusted local code. It is a deliberate bounded representation for model-authored programs; it is not an unrestricted Python/Pyro runner. No model-provided code, callback, import, path, tool request, expression or instruction is executed. Allowed specification strings are reserved names, roles, states and CPT row keys. Metadata and prose sit outside the executable specification.

The top-level object has exactly `schema_version: 1`, `task: "spooky"`, and `nodes`. Every node has exactly `name`, `kind`, `parents`, and `cpt`.

| Name | Kind | Domain |
| --- | --- | --- |
| `plausibility`, `execution_risk` | `observed` | `low`, `medium`, `high` |
| `improve` | `target` | `false`, `true` |
| Optional `h0`, `h1`, `h2` | `hidden` | `false`, `true` |

Exactly the two observed variables and target must exist once; zero to three hidden nodes are allowed. The author chooses any DAG over the declared variables, with at most three parents per node, including hidden dependencies, dependencies between ratings, or directions from/to the target. No fixed layer structure is imposed. Arrows specify a probability factorization, not verified causal effects. Both fixtures and a test with ratings as roots demonstrate different valid graph directions. A model may omit a useful edge or ignore a rating; this is permitted and is an inspectable modeling choice, not silently corrected.

The `parents` list is unique and lexicographically ordered. Each CPT must contain **every** assignment to the parents exactly once, and no others. Join parent state strings with `|` in that list's order; the key for a parentless node is the empty string. Each row is an object containing exactly the node's states and their probabilities. For example, a target with parents `["h0", "h1"]` has `false|false`, `false|true`, `true|false`, `true|true` rows, each with `false` and `true` probabilities.

## Validation, bounds, canonical form

- Maximum 65,536 UTF-8 bytes, nesting depth 8, six nodes, three parents per node. Names/domains are reserved and finite; cycles, self edges, missing parents, duplicate names and unknown fields are rejected. JSON object duplicate keys are rejected at every depth.
- Probabilities are numeric JSON literals 0, 1 or nonnegative plain decimals with at most 12 decimal places. No exponent notation, strings-as-numbers, booleans-as-numbers, NaN or infinities. Each probability lies in [0,1] and each row sums to **exactly** 1 using decimal/rational arithmetic. Endpoint probabilities are allowed; incomplete rows and excess rows are rejected.
- Strict JSON only: no comments, code fences, trailing content, expressions or external references. Parser size/depth is bounded before full decoding. Decimal digits and exponents are bounded before rational conversion. This limits arithmetic size as well as the number of worlds.
- Object keys and nodes are sorted in canonical output; irrelevant JSON order and trailing decimal zeros have no effect on the semantic SHA-256. Parent order must already be canonical because it defines CPT indexing. Raw UTF-8 SHA-256 is recorded separately, so formatting changes are still detected in a frozen original artifact. The in-memory network consists of frozen dataclasses and tuples.

## Inference semantics

For a complete assignment x, the network defines

`P(x) = product over nodes v of CPT_v(x_v | x_parents(v))`.

Given the observed rating pair e, enumerate all assignments to `improve` and the hidden variables, multiply the local factors, and compute

`Z(e) = sum over y,h of P(y,h,e)`

`P(improve=true | e) = [sum over h of P(true,h,e)] / Z(e)`.

There are at most `2^(3+1) = 16` assignments per evidence pair, and at most 144 across all nine pairs. Every probability, product, sum and ratio is a Python standard-library `Fraction` derived from exact decimal inputs. Only final display converts to a float. No sampling, optimizer, training or stochastic inference is needed. The target's true/false assignments are hypotheses being summed, not an observed outcome or a supplied label.

Each trace records the evidence mass, numerator, posterior, number of assignments, spec hash, local factors, joint weight and normalized posterior weight of each assignment. Before freeze, infer **all nine** rating pairs and require positive evidence mass for every pair. Their evidence masses must sum to exactly one. Freeze also records the number of distinct predictions and the minimum/maximum, flagging a constant forecast for inspection without rejecting a valid constant model.

Positive, locally normalized CPTs guarantee positive evidence mass, but zeros are permitted. Deterministic/exclusionary CPTs can make a rating pair impossible even when each rating value separately has positive marginal mass. If `Z(e) = 0`, conditioning is undefined. Reject the program during the nine-pair check; do not divide by zero, smooth its tables, clip probabilities, substitute C, or invent a result. Very small positive mass is handled exactly, not mistaken for zero by underflow. No monotonicity assumption is enforced; any scientifically implausible pattern should be inspected before freezing without consulting holdout performance.

These factorization and marginalization semantics follow standard finite Bayesian networks; the [Stanford CS228 notes](https://ermongroup.github.io/cs228-notes/representation/directed/) explain the DAG/CPT factorization. Exact discrete enumeration is also available in general systems such as [Pyro](https://pyro.ai/examples/enumeration.html); no such dependency is needed for this bounded interpreter.

## Fictional authored example and fixed baseline

The handwritten B example has no hidden variables and edges `improve -> plausibility`, `improve -> execution_risk`, and `plausibility -> execution_risk`. The last edge represents correlation between the ratings conditional on the target. This is a diagnostic model of their joint distribution; the arrows do not claim that future improvement causally creates a rating.

For high plausibility and low risk:

`P(true, high, low) = 0.4 * 0.6 * 0.7 = 0.168`.

`P(false, high, low) = 0.6 * 0.2 * 0.2 = 0.024`.

`P(true | high, low) = 0.168 / 0.192 = 7/8`.

All nine B posteriors have independent hand-calculated reference fractions in `tests/fixtures/three_arm/expected_answers.json`. C is translated by trusted adapter code directly from the preserved `config/fixture_bayes.json`: independent hidden soundness/execution factors feed their respective rating channels and the target. Its 9 posteriors are tested against a separate closed-form odds calculation, and the selected case is exactly `3881/5250`. The original files remain unchanged. No actual LLM authored this program or supplied the included responses.

Because only two ternary observations are allowed, any frozen program can produce at most nine distinct posteriors. Some allowed graphs can encode a full 3x3 prediction table. This is a small program-design study with visible conditional-independence assumptions, not evidence that richer hidden structure or a programming language must improve accuracy. The shared baseline and authored fixture probabilities are illustrative, uncalibrated choices; the real baseline needs scientific justification before holdout.

## Freeze, provenance, failures and retries

The future authoring policy is first attempt plus at most one validator-only repair. Tell the same model its syntax/schema/zero-support error; give no measured outcomes, score, or performance-based suggestions. Freeze the **first** valid program covering all nine pairs; do not sample valid alternatives and select a winner. No per-candidate authorship or repair is allowed. If both attempts fail, B fails for that model; keep A and C separately, report the missing B coverage, and use explicit matched valid rows for comparisons. A bad runtime response is logged under a frozen retry policy, not silently dropped.

Freeze binds the exact model ID, reported version/revision, serving provider, attempt, raw/canonical program hashes, rubric/protocol hashes, trusted evaluator version and source hash. The toy manifest also hashes the direct/rating fixtures, disabled model configuration, script, and saved prediction/trace artifacts. Recompute all nine posteriors and bindings on verification rather than trusting a `validated` flag. No-overwrite writes preserve saved artifacts; drift is an error. Checksums provide reproducibility and drift detection, not a signature proving who authored a file. A model ID/hash cannot freeze hosted weights: actual revision/provider metadata must be captured, and unavailable revision information disclosed.

## Scope and unresolved scientific choices

The authoring representation, bounded exact inference, all-three-arm comparison, and no-label design are now the proposed protocol. Before any real runs: review the rubric, language bounds and graph freedom; justify/freeze the shared baseline and authorship context; settle account, cost and retry settings; and freeze the complete prompt and split manifests. No real API runner, authorship prompt dispatcher, data preparation or held-out evaluation pipeline is implemented in this proof of concept.

Keep development and holdout disjoint by whole tree, grouping any cross-tree near duplicates. Prior inspection found three 12-row `spooky` trees; one reserved development tree leaves at most 24 held-out candidates. This pass reads no upstream JSONL or holdout labels. Use each candidate's actual parent, maintain opaque IDs and separate evaluation-only outcomes, review text for leaks, and preserve original outcomes only for the final ID join. Current authoring is label-free; allowing labeled development examples later would be a declared scientific change that must be applied consistently and frozen before holdout. A small public dataset also limits statistical claims and cannot establish absence of pretraining contamination.
