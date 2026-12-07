# Start here: restored program-authorship experiment

This is an additive, fictional offline proof of concept. It restores **one model-authored probabilistic program per model for Spooky**, reused across candidates. It supersedes the original README's two-arm study description; all original files and the working fixed-rule example are preserved unchanged. No actual LLM authored the included example, and no real model or dataset run has happened.

| Arm | What produces P(improve)? | Candidate evidence |
| --- | --- | --- |
| A | The LLM gives a direct numerical forecast in a fresh call | Blind proposal and actual-parent method context |
| B | A reusable probabilistic program authored by that same model, interpreted locally | That model's two saved ratings only |
| C | One shared fixed Bayesian baseline, interpreted by the same local engine | The exact same saved ratings as B |

**B/C holds the ratings fixed and compares program designs, including structure and probability tables. A is the end-to-end benchmark; it has different information and is not a matched-information aggregation control.** The old fixture's rating-only LLM probability (0.68) is not Arm A.

The four real IDs remain `google/gemini-4-neon`, `openai/gpt-6.2-astra`, `anthropic/claude-opus-5.5`, and `z-ai/glm-5.3`. `config/models.json` is unchanged and still disables all network execution. The additive `config/three_arm_protocol.json` describes the new research protocol, with execution also disabled.

## Exact offline commands

From `/Users/new/Documents/Ling3800/ai-rd-experiment-selection`, using the installed Python 3.12.4 standard library:

```sh
python3 -I -m unittest discover -s tests -p test_finite_bn.py -v
python3 -I examples/three_arm_fixture.py predict --run-dir runs/three-arm-example-001
python3 -I examples/three_arm_fixture.py score --run-dir runs/three-arm-example-001
```

Use a fresh run name: prediction refuses to reuse an existing directory, and scoring refuses to overwrite scores. The verified setup run is `runs/three-arm-setup-check/`. No dependency installation, API client, training, upstream execution, or execution of authored code is involved.

The fictional candidate and its answer key are reused from the original fixture. The new direct forecast is 0.65; the saved ratings are high plausibility and low execution risk. Exact results:

| Arm | Probability | One-case Brier error after fictional label 1 is revealed |
| --- | --- | --- |
| A | 13/20 = 0.65 | 49/400 = 0.1225 |
| B | 7/8 = 0.875 | 1/64 = 0.015625 |
| C | 3881/5250 ≈ 0.7392380952 | 1874161/27562500 ≈ 0.0679967710 |

These are invented arithmetic checks, not evidence that an arm wins. The authored B fixture has zero hidden nodes and a rating-to-rating edge; C retains the original two independent hidden factors. B is structurally different, not just new weights in C's graph.

## Files to read

- `docs/three_arm_design.md`: language, inference formula, scientific choices, failure policy, and remaining limits.
- `config/rating_rubric_v1.json`: frozen definitions and the low/medium/high enums shared across all models.
- `config/three_arm_protocol.json`: three arms, bounded grammar limits, model IDs, and pre-holdout freeze policy.
- `src/finite_bn.py`: trusted validator, exact rational inference, canonical hashes, and freeze checking. It does no file or network I/O.
- `tests/fixtures/three_arm/`: a handwritten stand-in for an authored spec, model/version provenance, direct forecast, saved ratings, and known answers.
- `tests/test_finite_bn.py`: known answers for all nine evidence combinations, graph freedom, malformed/cyclic/invalid/zero-evidence cases, bounds, normalization, and freeze drift.
- `examples/three_arm_fixture.py`: predict and score commands, fixed source paths, blind traces, frozen artifacts, and evaluation-only outcome join.
- `docs/three_arm_verification.json`: installation and verification receipt for this additive pass.

`predict` never opens the answer key or the file containing expected test answers. It saves `program_B.json`, `program_C.json`, `freeze.json`, `predictions.json`, `trace.json`, and `run_manifest.json`. Both programs are validated on all nine allowed rating pairs before use. `score` verifies frozen inputs and artifacts before opening the fictional answer key and joining by opaque ID; it writes `scores.json` separately.

This is a **small declarative probabilistic-programming language encoded in JSON**, with our own bounded, trusted interpreter. It does not use Pyro or another general-purpose package and does not run Python or arbitrary code supplied by a model. Future LLMs would author the graph and conditional tables in this language. General-purpose probabilistic code generation would be a separate design change.

No real split, real authorship request, or paid run is implemented here. Keep whole trees disjoint between development and holdout. The earlier inspection found only three 12-row `spooky` trees, so reserving one for development leaves at most 24 holdout candidates. The shared baseline parameters remain illustrative and need justification before the real protocol is frozen. Keep original scores, identity-bearing IDs/tree names, and intended direction out of prompts, and keep secrets outside the project.
