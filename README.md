# LLM-Authored Probabilistic Programs for AI R&D Experiment Selection

> LING 3800 Research Project (December 2026). This project tests whether frontier and open-weight LLMs can formalize their machine-learning intuition into reusable, exact Bayesian networks (*Model Synthesis Architectures*, Brooke-Wilson & Tenenbaum, 2026) in order to predict which proposed ML experiments will improve performance before running them (*EV-estimation*, Autolab AI, 2026).

---

## Research Question and Study Design

Given a proposed ML change and its immediate parent's `train.py` (with no candidate code diff and no outcome scores), we ask whether an LLM can write a compact, exact probabilistic program to forecast `P(improve)`, and how that compares to direct forecasting, in-context learning, and a fixed human Bayesian baseline.

We evaluate four models (`google/gemini-4-neon`, `openai/gpt-6.2-sol`, `anthropic/claude-opus-5.5`, and `z-ai/glm-5.3`) at `reasoning_effort: "high"` across 48 unseen holdout candidates from two Kaggle tasks in `EV-estimation`. The entire pipeline uses only the Python standard library, computes all Bayesian posteriors with exact rational `Fraction` arithmetic, and enforces whole-tree holdout splits with complete-grid reveal gates.

1. **Study 1: Spooky Author Identification (`spooky`, 24 holdout rows):** Models work with researcher-fixed variables (`plausibility` and `execution_risk` ∈ `{low, medium, high}`). We compare **Arm A** (direct forecast), **Arm B** (LLM-authored BN), and **Arm C** (a priori fixed human BN).
2. **Study 2: Leaf Classification (`leaf`, 24 holdout rows, 16 unseen Level-2 primary):** Models run a sequential Model Synthesis Architecture (MSA). Each LLM reads `root/train.py`, authors its own 2–4 observed variables (2–5 named states each, product ≤ 125, though models authored 2–4 states per variable) and optional hidden nodes ($M_0$), observes four Level-1 outcomes one by one, and revises its program ($M_0 \to M_1 \to M_2 \to M_3 \to M_4$). We score unseen Level-2 candidates in a $2 \times 2$ design comparing **A1** (direct 0-shot), **A2** (direct with observed Level-1 history), **B1** (static $M_0$), and **B2** (revised $M_4$).

---

## Study 1 Results: Spooky Author Identification (`n = 24` holdout)

The empirical holdout improvement rate was 10 / 24 (41.7%) overall and 8 / 12 (66.7%) on the `prompted_direction == improve` subset. Total holdout spend was $13.62 across 204 API calls.

![Study 1 Holdout Forecasting Skill (Brier Skill Score, Higher Is Better)](figures/study1_brier_comparison.svg)

| Model | Matched `n` | Arm A Brier | Arm B Brier | Arm C Brier | Common `n=18` Arm A | Arm A Regret@3 | Arm B & C Regret@3 | Spend |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-4-neon` | 19/24 | **0.0646** | 0.1505 | 0.1474 | 0.0674 | 0.0070 | **0.0052** | $12.28 |
| `openai/gpt-6.2-sol` | 24/24 | **0.1120** | 0.2124 | 0.2024 | **0.0575** | **0.0019** | 0.0136 | $0.36 |
| `anthropic/claude-opus-5.5` | 23/24 | **0.1501** | 0.2019 | 0.2024 | 0.0855 | **0.0000** | 0.0117 | $0.93 |
| `z-ai/glm-5.3` | 24/24 | **0.2173** | 0.2324 | 0.2378 | 0.1848 | **0.0077** | 0.0289 | $0.05 |

### Key Study 1 Findings
- **Why Arm A beat Arms B and C (rating-schema collapse):** **Arm A** beat both BNs on Brier score across all four models, and beat them on `Regret@3` on three of four (with Gemini as the exception). Across 96 model × candidate rating calls, the researcher-fixed `execution_risk` variable collapsed to `low` 87.5% of the time (84/96) and was rated `high` only once. That squeezed **Arm B** and **Arm C** into three coarse `plausibility` tiers whenever `execution_risk` was `low` (CPT posteriors spanning `0.250–0.750` in **Arm B**, with realized holdout values `0.250–0.670`, and `0.217–0.586` in **Arm C**), whereas **Arm A** could use the full code and proposal context (`0.02–0.99`).
- **Models authored calibrated priors without base-rate hints:** All four models converged on implied priors in `0.372–0.391`, which is closer to the `0.417` true holdout rate than **Arm C**'s `0.320`. Overall on `n = 24`, **Arm B** and **Arm C** essentially tied (`0.187–0.232` vs. `0.185–0.238`), yet **Arm B** beat **Arm C** on all four models on `spooky-kimi` and on the `prompted_direction == improve` subset.
- **Incomplete pools hide selection bias:** All five of Gemini's failed **Arm A** calls (`4× finish_reason=length` at 32k tokens plus `1×` connection reset) happened on `spooky-gpt` and included the three highest-error rows across the other models (mean cross-model **Arm A** Brier `0.343` on those five rows vs. `0.110` on the remaining seven `spooky-gpt` rows). On the fair 18-row common pool, `openai/gpt-6.2-sol` (`0.0575`, $0.36) beat `google/gemini-4-neon` (`0.0674`, $12.28).

![Study 1 Authored CPTs vs Fixed Arm C](figures/study1_authored_cpts_heatmap.svg)
![Study 1 Arm B vs Arm C Across Subcohorts](figures/study1_b_vs_c_by_base_rate.svg)

---

## Study 2 Results: Sequential MSA on Leaf Classification (`n = 16` unseen Level-2 holdout)

Empirical improvement rates were 5 / 8 (62.5%) on Level 1 and 5 / 16 (31.3%) on unseen Level 2. Raising `max_tokens` to `65536` solved truncation and gave 100% coverage (`16/16` Level 2, `24/24` total) across all three closed frontier models. The final resumed run manifest logged $14.14 across 257 API calls (excluding Gemini's pre-checkpoint Tree 1 segment).

![Study 2 Unseen Level-2 Forecasting Skill (Brier Skill Score, Higher Is Better)](figures/study2_level2_brier.svg)

| Model | Coverage (L2) | **A1** Direct (0-shot) | **A2** Direct (+L1 hist) | **B1** Static $M_0$ | **B2** Revised $M_4$ | **A2 Regret@3** | **B1 / B2 Regret@3** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-4-neon` | 16/16 | 0.1265 | **0.1002** | 0.1714 | 0.1742 | **0.0000** | 0.0055 / 0.0055 |
| `openai/gpt-6.2-sol` | 16/16 | **0.1196** | 0.1506 | 0.2211 | 0.2143 | **0.0000** | 0.0055 / 0.0307 |
| `anthropic/claude-opus-5.5` | 16/16 | 0.1319 | **0.1227** | 0.2826 | 0.2959 | **0.0000** | 0.0055 / 0.0750 |
| `z-ai/glm-5.3` | 16/16 *(A only)* | 0.2549 | **0.1812** | *failed $M_0$* | *failed $M_0$* | 0.0028 | — |

![Study 2 Sequential Revision Trajectory](figures/study2_revision_trajectory.svg)

### Key Study 2 Findings
- **Self-authored variables fixed collapse on Gemini:** Gemini came up with four balanced domain variables per tree (such as `change_lever`, `inductive_bias_fit`, `parent_headroom`, and `validation_rigor`), producing 95–108 distinct exact posteriors across its $M_0$–$M_4$ tables (`0.031–0.895` across all cells, with realized Level-2 **B2** forecasts spanning `0.050–0.894`). Variable quality tracked MSA performance closely. Gemini reached the best MSA Brier (`0.1714 / 0.1742`) and `Regret@3 = 0.0055`, whereas GPT-6.2 Sol authored two variables that still collapsed (`evaluation_evidence=unresolved` and `validation_basis=weak` on 12/12 candidates each), leaving it near the constant baseline (`0.2211 / 0.2143`).
- **Structural DAG expansion (`Box 1 → Box 2`):** Two frontier models expanded their latent DAG structure on their own after unexpected Level-1 outcomes. On Tree 2 (`M_2 → M_3`), Gemini split its latent node into `h0` (discriminative class-separation signal) and `h1` (calibration and leak-free generalization) after shrinkage LDA regressed by `-0.2396`. On Tree 1 (`M_1 → M_2`), Claude Opus 5.5 added a second hidden node `h1` after an exact zero-gain tie at Step 2.
- **In-context learning (A2) still beat discrete BN revision (B2):** Across all three closed models that produced a valid BN, revising the program lowered Level-2 mean optimistic bias relative to static $M_0$ (`+0.115 → +0.099` on Gemini, `+0.130 → +0.116` on Sol, and `+0.141 → +0.120` on Opus). Hand-editing 30–48 discrete CPT rows (spanning 24–108 observed state combinations) from four Level-1 outcomes remained noisier than **A2** though. **A2** beat **B2** on all three of those models, beat **A1** on 3 of 4 models overall (and on all 4 models on the Level-2 `improve`-direction subset), and hit `Regret@3 = 0.0000` across all three closed models.
- **Open-weight synthesis gap:** `z-ai/glm-5.3` passed Study 1's fixed two-variable schema after one repair call, yet failed 0/2 trees when asked to synthesize custom variables and matching CPTs in Study 2. This backs up Brooke-Wilson & Tenenbaum's point that off-the-shelf LLMs are trained overwhelmingly on deterministic software rather than probabilistic mental models.

---

## Limitations and Takeaways

1. **Small-N empirical scope:** Our holdout sets cover 48 candidates across 4 trees and 2 Kaggle tasks (`spooky` and `leaf`). This makes it a focused diagnostic study rather than a large-scale benchmark over all ML research.
2. **Public dataset and `worsen` proposals:** Because `EV-estimation` is public, pretraining exposure cannot be ruled out, although within-model arm comparisons hold that exposure constant. Half of the Study 1 holdout rows (`12/24`) and `12/16` of the Study 2 Level-2 rows also come from `prompted_direction == worsen`, which sharpens zero-shot **Arm A** compared to purely earnest R&D proposals. We report evaluation-only `improve`-subset breakdowns for both studies to keep that transparent.
3. **Discrete BNs vs. continuous PPLs:** Even when a model authors balanced discrete variables (up to 108 distinct posteriors), compressing code and proposal context into coarse buckets drops directional plausibility and episodic memory of failed algorithms. Hand-editing 30–48 discrete CPT rows from four binary outcomes also lags automated Bayesian parameter updating in continuous probabilistic programs.

---

## Repository Structure and Reproducing Scores

All live API execution is disabled by default in [`config/models.json`](config/models.json). Only the Python 3.10+ standard library is required (zero external dependencies).

```text
run_study1.py                  Study 1 CLI: prepare, check-models, run, reveal, score
run_study2.py                  Study 2 CLI: prepare, run [--resume], reveal, score
src/
  bn.py                        Exact rational Bayesian network validator & solver (Study 1 & 2)
  data.py                      Blind EV-estimation loader, score masking, and holdout reveal gate
  llm.py                       Minimal stdlib OpenRouter client (.env, retries, USD budget cap)
  eval.py                      Exact rational Brier, BSS, and tie-averaged Regret@3 evaluator
config/
  models.json                  4 OpenRouter models + settings (disabled by default)
  study1.json                  Study 1 prompts, two-rating rubric, and fixed Arm C baseline (8/25)
  study2.json                  Study 2 sequential MSA synthesis, revision, and evaluation prompts
results/
  study1_spooky/               Final Study 1 holdout predictions, authored BNs, outcomes & scores
  study2_leaf/                 Final Study 2 holdout predictions, M_0..M_4 BNs, outcomes & scores
figures/                       Published SVG charts for Study 1 and Study 2
```

To verify the published holdout scores locally ($0, zero network):

```sh
python3 run_study1.py score --run results/study1_spooky
python3 run_study2.py score --run results/study2_leaf
```
