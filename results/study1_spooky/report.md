# Spooky Experiment Report (live / holdout)

- **Scientific results:** `True`
- **Split:** `holdout` (24 candidates)
- **Common all-models × all-arms pool:** `18` candidates
- **API calls:** `204`
- **Outcomes provenance:** `real_holdout_outcomes_evaluation_only`
- **Total USD spend:** `$13.6207207124` (cap `$30`)

## Primary Comparison: Brier Score & Top-3 Regret (Matched All-Arms Pool)

| Model | Matched n | Arm A Brier | Arm B Brier | Arm C Brier | Arm A Regret@3 | Arm B Regret@3 | Arm C Regret@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `google/gemini-4-neon` | 19/24 | 0.0646 | 0.1505 | 0.1474 | 0.0070 | 0.0052 | 0.0052 |
| `openai/gpt-6.2-sol` | 24/24 | 0.1120 | 0.2124 | 0.2024 | 0.0019 | 0.0136 | 0.0136 |
| `anthropic/claude-opus-5.5` | 23/24 | 0.1501 | 0.2019 | 0.2024 | 0.0000 | 0.0117 | 0.0117 |
| `z-ai/glm-5.3` | 24/24 | 0.2173 | 0.2324 | 0.2378 | 0.0077 | 0.0289 | 0.0289 |

## Arm B Authored Programs & Coverage

| Model | Authorship | Attempts | Hidden | Distinct Ps | Constant? | DAG Edges | Valid (A / B / C) |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `google/gemini-4-neon` | `ok` | 1 | 0 | 9 | no | plausibility->execution_risk, execution_risk->improve, plausibility->improve | 19 / 24 / 24 |
| `openai/gpt-6.2-sol` | `ok` | 1 | 0 | 9 | no | execution_risk->improve, plausibility->improve | 24 / 24 / 24 |
| `anthropic/claude-opus-5.5` | `ok` | 1 | 0 | 8 | no | execution_risk->improve, plausibility->improve | 23 / 24 / 24 |
| `z-ai/glm-5.3` | `ok` | 2 | 0 | 7 | no | execution_risk->improve, plausibility->improve | 24 / 24 / 24 |

## Token Usage & Cost

| Model | Calls | Prompt Tokens | Completion Tokens | Reasoning Tokens | Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `google/gemini-4-neon` | 56 | 114316 | 795827 | 794614 | `$12.280353` |
| `openai/gpt-6.2-sol` | 49 | 90051 | 13418 | 12234 | `$0.3592340` |
| `anthropic/claude-opus-5.5` | 49 | 146735 | 17396 | 15973 | `$0.934860` |
| `z-ai/glm-5.3` | 50 | 90708 | 28553 | 27510 | `$0.0462737124` |

## Descriptive `prompted_direction == improve` Subset (Matched Pool)

| Model | Improve n | Arm A Brier | Arm B Brier | Arm C Brier |
| --- | ---: | ---: | ---: | ---: |
| `google/gemini-4-neon` | 9/12 | 0.0697 | 0.1772 | 0.1832 |
| `openai/gpt-6.2-sol` | 12/12 | 0.1361 | 0.2272 | 0.2488 |
| `anthropic/claude-opus-5.5` | 11/12 | 0.2011 | 0.2513 | 0.2689 |
| `z-ai/glm-5.3` | 12/12 | 0.2462 | 0.2669 | 0.3078 |

## Metric & Tie Notes

- Brier scores probability of any positive gain; top-3 regret evaluates observed gain magnitude and is descriptive.
- Uniform exact averaging over boundary-tie subsets; applied identically to A, B and C.
