# Study 2 MSA Report — Leaf Classification (live / holdout)

- **Scientific results:** `True`
- **Split:** `holdout` (24 total: 8 Level-1, 16 Level-2)
- **Common Level-2 all-models × all-arms pool:** `0` / `16`
- **API calls:** `257`
- **Total USD spend:** `$14.1375181920` (cap `$30`)

## 1. Primary Comparison: Unseen Level-2 Holdout (Matched All-Arms Pool)

| Model | Matched L2 | A1 Direct (0-shot) | A2 Direct (+L1 hist) | B1 Static M_0 | B2 Revised M_4 | B2 Regret@3 | A2 Regret@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `google/gemini-4-neon` | 16/16 | 0.1265 | 0.1002 | 0.1714 | 0.1742 | 0.0055 | 0.0000 |
| `openai/gpt-6.2-sol` | 16/16 | 0.1196 | 0.1506 | 0.2211 | 0.2143 | 0.0307 | 0.0000 |
| `anthropic/claude-opus-5.5` | 16/16 | 0.1319 | 0.1227 | 0.2826 | 0.2959 | 0.0750 | 0.0000 |
| `z-ai/glm-5.3` | 0/16 | n/a | n/a | n/a | n/a | n/a | n/a |

## 2. Full Cohort (Level 1 + Level 2 Combined, Matched Pool)

| Model | Matched All | A1 Brier | A2 Brier | B1 Static M_0 | B2 Sequential M_t |
| --- | ---: | ---: | ---: | ---: | ---: |
| `google/gemini-4-neon` | 24/24 | 0.0971 | 0.0866 | 0.1540 | 0.1567 |
| `openai/gpt-6.2-sol` | 24/24 | 0.0898 | 0.1118 | 0.2324 | 0.2291 |
| `anthropic/claude-opus-5.5` | 24/24 | 0.1310 | 0.1148 | 0.2542 | 0.2679 |
| `z-ai/glm-5.3` | 0/24 | n/a | n/a | n/a | n/a |

## 3. Sequential Model Synthesis & Revision Trajectory (M_0 -> M_4)

| Model | Tree | Stage | Status (Att.) | Hidden | Implied Prior | Distinct Ps | Revision Note |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `google/gemini-4-neon` | `t_3baf446d9b12` | `m0` | `ok` (2) | 1 | 0.459 | 96 | Initial prior M_0 for Leaf Classification (99 classes, small-N tabular descriptors plus optional leaf images,  |
| `google/gemini-4-neon` | `t_3baf446d9b12` | `m1` | `ok` (1) | 1 | 0.467 | 95 | Step 1 confirmed M_0's strong prediction (P=0.8756; observed log-loss gain +0.0653) for low-risk, high-novelty |
| `google/gemini-4-neon` | `t_3baf446d9b12` | `m2` | `ok` (1) | 1 | 0.445 | 95 | Step 2 (CV-tuned uniform probability shrinkage, rated poor inductive fit, low novelty, low risk) tied the pare |
| `google/gemini-4-neon` | `t_3baf446d9b12` | `m3` | `ok` (1) | 1 | 0.461 | 95 | Step 3 (adding 48 classical CV features extracted from raw binary leaf images, rated feature_or_image, strong  |
| `google/gemini-4-neon` | `t_3baf446d9b12` | `m4` | `ok` (1) | 1 | 0.436 | 106 | Step 4 (replacing LogisticRegression with an equal-weighted soft-voting ensemble of LR, KNN, LDA, and HistGrad |
| `google/gemini-4-neon` | `t_82990394cfda` | `m0` | `ok` (1) | 1 | 0.430 | 101 | Initial M_0 prior Bayesian network for Leaf Classification (99-class, small-sample multi-class log loss) captu |
| `google/gemini-4-neon` | `t_82990394cfda` | `m1` | `ok` (1) | 1 | 0.447 | 102 | Conservative Bayesian update after Step 1: a nonlinear Nyström RBF feature representation (parent_headroom=hig |
| `google/gemini-4-neon` | `t_82990394cfda` | `m2` | `ok` (1) | 1 | 0.461 | 101 | Conservative Bayesian update after Step 2: out-of-fold single-temperature calibration on the baseline logistic |
| `google/gemini-4-neon` | `t_82990394cfda` | `m3` | `ok` (1) | 2 | 0.441 | 108 | Factored latent structure into h0 (discriminative class-separation signal given change_lever and inductive_bia |
| `google/gemini-4-neon` | `t_82990394cfda` | `m4` | `ok` (1) | 2 | 0.463 | 108 | Retained M3's factored two-latent DAG (h0: discriminative signal, h1: probability calibration and leak-free ge |
| `openai/gpt-6.2-sol` | `t_3baf446d9b12` | `m0` | `ok` (2) | 0 | 0.429 | 36 | These are judgmental priors, not fitted frequencies. Score every change against the actual immediate parent: t |
| `openai/gpt-6.2-sol` | `t_3baf446d9b12` | `m1` | `ok` (1) | 0 | 0.432 | 36 | Cross-validated regularization reduced log loss by 0.065254 against the immediate parent, counting as one succ |
| `openai/gpt-6.2-sol` | `t_3baf446d9b12` | `m2` | `ok` (1) | 0 | 0.428 | 36 | Cross-validated regularization improved log loss, while uniform shrinkage tied its immediate parent and theref |
| `openai/gpt-6.2-sol` | `t_3baf446d9b12` | `m3` | `ok` (1) | 0 | 0.432 | 36 | Adding image features improved log loss by 0.043142 relative to the immediate parent. Applying the same beta-B |
| `openai/gpt-6.2-sol` | `t_3baf446d9b12` | `m4` | `ok` (1) | 0 | 0.430 | 36 | The soft-voting ensemble had a paired gain of -0.166007, so it counts as one non-improvement despite a forecas |
| `openai/gpt-6.2-sol` | `t_82990394cfda` | `m0` | `ok` (2) | 0 | 0.424 | 26 | Probabilities are elicited starting values, not empirical estimates. Use the actual immediate parent, not the  |
| `openai/gpt-6.2-sol` | `t_82990394cfda` | `m1` | `ok` (1) | 0 | 0.431 | 26 | The Nyström candidate's paired gain of 0.030137 versus its immediate parent counts as one success. Updating th |
| `openai/gpt-6.2-sol` | `t_82990394cfda` | `m2` | `ok` (1) | 0 | 0.434 | 26 | Temperature scaling reduced log loss by 0.07921 versus its immediate parent, counting as one success without c |
| `openai/gpt-6.2-sol` | `t_82990394cfda` | `m3` | `ok` (1) | 0 | 0.428 | 26 | Shrinkage LDA had a paired gain of -0.239633, so it contributes one non-improvement without changing its pre-e |
| `openai/gpt-6.2-sol` | `t_82990394cfda` | `m4` | `ok` (1) | 0 | 0.431 | 26 | The regularization search had a paired gain of 0.064566, so it adds one success to targeted/unresolved/low wit |
| `anthropic/claude-opus-5.5` | `t_3baf446d9b12` | `m0` | `ok` (2) | 1 | 0.362 | 36 | Initial M_0: the change type acts through a latent 'targets a real bottleneck' variable. Parent saturation and |
| `anthropic/claude-opus-5.5` | `t_3baf446d9b12` | `m1` | `ok` (1) | 1 | 0.376 | 36 | M_1: The first observation was a CV-tuned C on a baseline-like parent with a low-risk change. It produced a la |
| `anthropic/claude-opus-5.5` | `t_3baf446d9b12` | `m2` | `ok` (2) | 2 | 0.335 | 36 | M_2 (validator repair): The previous spec gave improve four parents, which exceeds the limit of three. I restr |
| `anthropic/claude-opus-5.5` | `t_3baf446d9b12` | `m3` | `ok` (1) | 2 | 0.346 | 36 | M_3: Step 3 added image-derived shape features to a baseline_like parent at medium risk. It improved clearly ( |
| `anthropic/claude-opus-5.5` | `t_3baf446d9b12` | `m4` | `ok` (2) | 2 | 0.328 | 36 | M_4: Step 4 replaced the baseline logistic regression with an unweighted soft-voting ensemble (LR, kNN, LDA an |
| `anthropic/claude-opus-5.5` | `t_82990394cfda` | `m0` | `ok` (1) | 0 | 0.399 | 15 | M_0 has no hidden variables. Improvement odds are highest for validated regularisation tuning or calibration o |
| `anthropic/claude-opus-5.5` | `t_82990394cfda` | `m1` | `ok` (1) | 0 | 0.413 | 16 | Single observation: a high-risk Nystroem RBF feature transform on a weak C=1 logistic parent improved (gain 0. |
| `anthropic/claude-opus-5.5` | `t_82990394cfda` | `m2` | `ok` (1) | 0 | 0.432 | 17 | Second observation: a CV-fitted single-temperature calibration of the weak C=1 logistic parent improved strong |
| `anthropic/claude-opus-5.5` | `t_82990394cfda` | `m3` | `ok` (2) | 0 | 0.425 | 20 | Third observation: replacing the weak C=1 logistic parent with shrinkage LDA (model_or_ensemble, high risk, we |
| `anthropic/claude-opus-5.5` | `t_82990394cfda` | `m4` | `ok` (1) | 0 | 0.437 | 20 | Fourth observation: CV-selected C for the weak C=1 logistic parent (reg_or_calibration, low risk, weak parent) |
| `z-ai/glm-5.3` | `t_3baf446d9b12` | `m0` | `failed` (2) | - | - | - | invalid_msa_bn_spec |
| `z-ai/glm-5.3` | `t_82990394cfda` | `m0` | `failed` (2) | - | - | - | invalid_msa_bn_spec |

## 4. Authored Observed Variable Usage (Collapse Diagnostic)

- **`google/gemini-4-neon`:**
  - `change_axis`: `feature_or_image`=1, `minor_or_ablation`=1, `model_or_ensemble`=6, `tuning_or_calibration`=4
  - `change_lever`: `ensemble_blend`=1, `feature_or_image`=3, `model_switch`=3, `reg_calib_tune`=5
  - `execution_and_prob_risk`: `high`=3, `low`=5, `moderate`=4
  - `inductive_bias_fit`: `moderate`=4, `strong`=8
  - `inductive_fit`: `moderate`=4, `poor`=4, `strong`=4
  - `novelty_over_parent`: `high`=5, `low`=5, `moderate`=2
  - `parent_headroom`: `high`=8, `medium`=4
  - `validation_rigor`: `high`=5, `low`=4, `moderate`=3
- **`openai/gpt-6.2-sol`:**
  - `change_fit`: `plausible`=10, `targeted`=2
  - `discrimination_change`: `adds_signal`=5, `keeps_signal`=6, `risks_signal`=1
  - `evaluation_evidence`: `unresolved`=12
  - `implementation_risk`: `low`=10, `moderate`=2
  - `probability_change`: `guards`=6, `neutral`=6
  - `validation_basis`: `weak`=12
- **`anthropic/claude-opus-5.5`:**
  - `change_type`: `feature_engineering`=4, `features`=1, `minor`=1, `model_change`=6, `model_or_ensemble`=4, `reg_or_calibration`=4, `tune_reg_calib`=4
  - `overfit_risk`: `high`=3, `low`=9
  - `parent_strength`: `baseline_like`=7, `improved`=5, `moderate`=4, `weak`=8
  - `risk_level`: `high`=3, `low`=4, `medium`=5
- **`z-ai/glm-5.3`:**

## 5. Token Usage & Cost

| Model | Calls | Prompt Tokens | Completion Tokens | Reasoning Tokens | Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `google/gemini-4-neon` | 41 | 112156 | 672251 | 652020 | `$10.420233` |
| `openai/gpt-6.2-sol` | 82 | 194646 | 49716 | 26929 | `$0.9804264` |
| `anthropic/claude-opus-5.5` | 84 | 330748 | 67688 | 37983 | `$2.676752` |
| `z-ai/glm-5.3` | 50 | 113696 | 37301 | 30099 | `$0.0601067920` |
