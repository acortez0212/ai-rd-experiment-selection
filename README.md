# LLM-Authored Probabilistic Programs for AI R&D Experiment Selection

> **LING 3800 Research Project (December 2026)** — Testing whether frontier and open-weight LLMs can formalize their machine-learning intuition into reusable, exact Bayesian networks (*Model Synthesis Architectures*, Brooke-Wilson & Tenenbaum, 2026) to predict which proposed ML experiments will improve performance before running them (*EV-estimation*, Autolab AI, 2026).

---

## Research Question & Two-Study Arc

Given a proposed ML change and its immediate parent's `train.py` (with **no** candidate code diff and **no** outcome scores), we ask: **can an LLM write its own compact, exact probabilistic program to forecast `P(improve)` — and how does that compare to direct forecasting, in-context learning, and a fixed human Bayesian baseline?**

We evaluate four models (`google/gemini-4-neon`, `openai/gpt-6.2-sol`, `anthropic/claude-opus-5.5`, `z-ai/glm-5.3`) at `reasoning_effort: "high"` across **48 unseen holdout ML candidates** on two independent Kaggle tasks from `EV-estimation` (zero external Python dependencies; all exact rational `Fraction` Bayesian inference; strict whole-tree holdout splits and complete-grid reveal gates):

1. **Study 1 — Spooky Author Identification (`spooky`, 24 holdout rows):** *Researcher-fixed variables* (`plausibility`, `execution_risk` ∈ `{low, medium, high}`) comparing **Arm A** (direct forecast), **Arm B** (LLM-authored BN), and **Arm C** (a priori human fixed BN).
2. **Study 2 — Leaf Classification (`leaf`, 24 holdout rows; 16 unseen Level-2 primary):** *True Sequential Model Synthesis Architecture (MSA)* — each LLM reads `root/train.py`, **authors its own 2–4 observed variables + optional hidden nodes ($M_0$)**, observes Level-1 outcomes one by one, **revises its program ($M_0 \to M_1 \to M_2 \to M_3 \to M_4$)**, and forecasts unseen Level-2 candidates in a fair 2×2 design (**A1** direct 0-shot, **A2** direct + observed Level-1 history, **B1** static $M_0$, **B2** revised $M_4$).

---

## Study 1 Results — Spooky Author Identification (`n = 24` holdout)

Empirical holdout improvement rate: **10 / 24 (41.7%)** overall; **8 / 12 (66.7%)** on `prompted_direction == improve`. Total holdout spend: **$13.62** (204 API calls).

![Study 1 Holdout Forecasting Skill (Brier Skill Score, Higher Is Better)](docs/figures/study1_brier_comparison.svg)

| Model | Matched `n` | Arm A Brier | Arm B Brier | Arm C Brier | Common `n=18` Arm A | Arm A Regret@3 | Arm B & C Regret@3 | Spend |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-4-neon` | 19/24 | **0.0646** | 0.1505 | 0.1474 | 0.0674 | 0.0070 | **0.0052** | $12.28 |
| `openai/gpt-6.2-sol` | 24/24 | **0.1120** | 0.2124 | 0.2024 | **0.0575** | **0.0019** | 0.0136 | $0.36 |
| `anthropic/claude-opus-5.5` | 23/24 | **0.1501** | 0.2019 | 0.2024 | 0.0855 | **0.0000** | 0.0117 | $0.93 |
| `z-ai/glm-5.3` | 24/24 | **0.2173** | 0.2324 | 0.2378 | 0.1848 | **0.0077** | 0.0289 | $0.05 |

### Key Study 1 Findings
- **Why Arm A beat Arms B & C (rating-schema collapse):** Across 96 model × candidate rating calls, our researcher-fixed `execution_risk` variable collapsed to `low` **87.5% of the time** (and `high` only **once**), effectively compressing B and C into 3 coarse `plausibility` buckets (`0.15–0.75`) while Arm A output sharp probabilities (`0.02–0.99`).
- **LLMs authored well-calibrated BNs without seeing any base rate:** All four models independently authored implied priors in `0.372–0.391` (close to the true `0.417` rate), tied our fixed Arm C baseline overall (`n = 24`: `0.187–0.232` vs. `0.185–0.238`), and **beat Arm C on all 4 models** on the realistic `prompted_direction == improve` subset.
- **Fair common-pool accounting exposed a selection-bias trap:** All 5 of Gemini's failed Arm A calls (`4× finish_reason=length` at 32k tokens + `1×` reset) occurred on the 5 hardest `spooky-gpt` rows. On the fair 18-row common pool, **`openai/gpt-6.2-sol` (`0.0575`, $0.36)** beat `google/gemini-4-neon` (`0.0674`, $12.28).

![Study 1 Authored CPTs vs Fixed Arm C](docs/figures/study1_authored_cpts_heatmap.svg)
![Study 1 Arm B vs Arm C Across Subcohorts](docs/figures/study1_b_vs_c_by_base_rate.svg)

---

## Study 2 Results — Sequential MSA on Leaf Classification (`n = 16` unseen Level-2 holdout)

Empirical improvement rates: **5 / 8 (62.5%)** on Level 1; **5 / 16 (31.2%)** on unseen Level 2. Raising `max_tokens` to `65536` yielded **100% coverage (`16/16` Level 2, `24/24` total)** across all three closed frontier models.

![Study 2 Unseen Level-2 Forecasting Skill (Brier Skill Score, Higher Is Better)](docs/figures/study2_level2_brier.svg)

| Model | Coverage (L2) | **A1** Direct (0-shot) | **A2** Direct (+L1 hist) | **B1** Static $M_0$ | **B2** Revised $M_4$ | **A2 Regret@3** | **B1 / B2 Regret@3** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-4-neon` | 16/16 | 0.1265 | **0.1002** | 0.1714 | 0.1742 | **0.0000** | 0.0055 / 0.0055 |
| `openai/gpt-6.2-sol` | 16/16 | **0.1196** | 0.1506 | 0.2211 | 0.2143 | **0.0000** | 0.0055 / 0.0307 |
| `anthropic/claude-opus-5.5` | 16/16 | 0.1319 | **0.1227** | 0.2826 | 0.2959 | **0.0000** | 0.0055 / 0.0750 |
| `z-ai/glm-5.3` | 16/16 *(A only)* | 0.2549 | **0.1812** | *failed $M_0$* | *failed $M_0$* | 0.0028 | — |

![Study 2 Sequential Revision Trajectory](docs/figures/study2_revision_trajectory.svg)

### Key Study 2 Findings
- **Variable synthesis eliminated collapse on Gemini — and variable quality predicted MSA accuracy:** Gemini invented 4 balanced domain variables (`inductive_fit`, `validation_rigor`, `execution_and_prob_risk`, `change_axis/lever`) with **95–108 distinct exact probabilities (`0.05–0.89`)**, achieving the strongest MSA Brier (`0.171 / 0.174`) and `Regret@3 = 0.0055`. By contrast, GPT-6.2 Sol authored two variables that still collapsed (`evaluation_evidence: unresolved=12/12`, `validation_basis: weak=12/12`), yielding weaker MSA Brier (`0.221 / 0.214`).
- **Live structural model expansion (`Box 1 → Box 2`):** Both Gemini (Tree 2, `m2 → m3`: factoring latent structure into `h0` discriminative signal and `h1` calibration/generalization) and Claude Opus 5.5 (Tree 1, `m1 → m2`: expanding from 1 to 2 hidden nodes) performed genuine DAG expansion after observing Level-1 surprises.
- **In-context learning (`A2`) still beat discrete BN revision (`B2`):** Every frontier model's `B2` reduced Level-2 mean optimistic bias relative to `B1` (`+0.115→+0.099` Gemini, `+0.130→+0.116` Sol, `+0.141→+0.120` Opus), yet hand-revising 36–108-cell discrete CPTs from 4 Level-1 outcomes remained noisier than `A2`, which beat `A1` on 3/4 models and hit **`Regret@3 = 0.0000` on all 3 frontier models**.
- **Open-weight synthesis cliff:** `z-ai/glm-5.3` succeeded on Study 1's fixed 2-variable schema (via 1 repair) but failed `0/2` trees on Study 2's richer variable-synthesis schema — echoing Brooke-Wilson & Tenenbaum's observation that current LLMs are not yet trained specifically to write "code for thinking."

---

## Honest Limitations & Takeaways

1. **Small-N empirical scope:** 48 holdout candidates across 4 trees and 2 Kaggle tasks (`spooky`, `leaf`) — designed as a tightly controlled empirical case study, not a statistically powered benchmark over all ML R&D.
2. **Pretraining & dataset artifacts:** `EV-estimation` is public, and half of its proposals were originally `prompted_direction == worsen` (making zero-shot Arm A sharper than in pure `improve` R&D, which we account for via evaluation-only `improve`-subset reporting).
3. **Finite discrete BNs vs. continuous PPLs:** Even with LLM-authored discrete variables (up to 108 distinct posteriors), discretizing rich code+proposal reasoning loses signal relative to end-to-end neural forecasting, and hand-editing large CPTs from 4 observations lags continuous/parametric Bayesian updating.

---

## Repository Structure & Reproducing Offline

All live network execution is **disabled by default** in [`config/models.json`](config/models.json). Only the Python 3.9+ standard library is required (tested on Python 3.12).

```text
spooky.py                      Study 1 CLI (prepare, run, check-models, run-live, export-*, score, report)
msa.py                         Study 2 CLI (prepare, run, run-live [--resume], export-*, score, report)
config/
  models.json                  4 confirmed OpenRouter models, high reasoning, 64k cap, disabled by default
  arm_c_baseline_v1.json       Approved a priori Study 1 Arm C baseline (implied prior 8/25 = 0.320)
  prompts_v1.json              Frozen Study 1 prompt templates
  msa_leaf_protocol.json       Study 2 2x2 sequential MSA protocol
  msa_prompts_v1.json          Frozen Study 2 synthesis, revision, extraction, and A1/A2 prompts
  rating_rubric_v1.json        Frozen Study 1 two-rating rubric
  offline_protocol.json        Study 1 protocol and 5B reveal policy
src/
  finite_bn.py                 Study 1 exact rational BN validator & enumerator (finite-bn-json/1)
  msa_bn.py                    Study 2 generalized LLM-authored-variable BN engine (finite-bn-msa/1)
  spooky_data.py / msa_data.py Blind lexical JSON projection, score masking, causal L1 observer, holdout gates
  spooky_runner.py / msa_runner.py  Offline mock + authorized live orchestrators and exact scorers
  openrouter_client.py         Stdlib OpenRouter HTTPS client (spend cap, no fallback, secret redaction)
  spooky_eval.py               Exact rational Brier + combinatorial tie-averaged Regret@3
  spooky_report.py / msa_report.py  Markdown report generators
docs/figures/                  Published SVG charts for Study 1 and Study 2
tests/                         70 offline unit tests (strictly synthetic temp data, zero network/real outcomes)
vendor/EV-estimation/          Independent unmodified read-only checkout (pinned in docs/upstream.json)
```

### Run the full offline test suite (70 tests, $0, zero network)
```sh
python3 -B -I -m unittest discover -s tests -p 'test_*.py' -v
```

### Historical design & pipeline walkthrough docs
- [`README_PIPELINE.md`](README_PIPELINE.md) — Detailed Study 1 offline/live pipeline architecture
- [`README_THREE_ARMS.md`](README_THREE_ARMS.md) & [`docs/three_arm_design.md`](docs/three_arm_design.md) — Bounded BN language & three-arm specification
- [`docs/source_schema.md`](docs/source_schema.md) — Upstream `EV-estimation` schema inspection & parent-score caveat

*Disclosure: Pipeline code and verification harnesses were built with AI coding assistance (Codex, Claude, and Gemini); study design choices, experimental interpretation, and final write-up are Alan's.*
