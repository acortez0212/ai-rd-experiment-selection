# LING 3800 Deep Holdout Analysis — `runs/holdout-final-v1`

All results below are from the single frozen primary holdout evaluation (`runs/holdout-final-v1`, 24 candidates across `spooky-gpt` and `spooky-kimi`, `scientific_results: true`, total spend **$13.62** / 204 API calls, cap $30). No holdout labels were decoded until the complete `4 models x 24 candidates x 3 arms` prediction grid was frozen and checksum-verified.

## 1. Headline Tables

Empirical holdout improvement base rate: **10 / 24 (41.7%)** overall; **8 / 12 (66.7%)** on `prompted_direction == improve`.

### 1A. Primary Per-Model Matched All-Arms Pool (Lower Is Better)

| Model | Matched n | Arm A Brier | Arm B Brier | Arm C Brier | Arm A Regret@3 | Arm B Regret@3 | Arm C Regret@3 | Spend |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-4-neon` | 19/24 | **0.0646** | 0.1505 | 0.1474 | 0.0070 | **0.0052** | **0.0052** | $12.28 |
| `openai/gpt-6.2-sol` | 24/24 | **0.1120** | 0.2124 | 0.2024 | **0.0019** | 0.0136 | 0.0136 | $0.36 |
| `anthropic/claude-opus-5.5` | 23/24 | **0.1501** | 0.2019 | 0.2024 | **0.0000** | 0.0117 | 0.0117 | $0.93 |
| `z-ai/glm-5.3` | 24/24 | **0.2173** | 0.2324 | 0.2378 | **0.0077** | 0.0289 | 0.0289 | $0.05 |

### 1B. Full n = 24 Matched B vs. C Comparison (100% Rating Coverage)

| Model | n | Arm B (Authored) Brier | Arm C (Fixed) Brier | B - C | Arm B & C Regret@3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-4-neon` | 24 | 0.1871 | **0.1849** | +0.0022 | 0.0079 |
| `openai/gpt-6.2-sol` | 24 | 0.2124 | **0.2024** | +0.0100 | 0.0136 |
| `anthropic/claude-opus-5.5` | 24 | **0.2002** | 0.2011 | -0.0009 | 0.0069 |
| `z-ai/glm-5.3` | 24 | **0.2324** | 0.2378 | -0.0054 | 0.0289 |

### 1C. Common All-Models x All-Arms Pool (n = 18 Identical Rows)

| Model | n | Arm A Brier | Arm B Brier | Arm C Brier | Arm A Regret@3 | Arm B & C Regret@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `openai/gpt-6.2-sol` | 18 | **0.0575** | 0.2050 | 0.1940 | **0.0000** | 0.0054 |
| `google/gemini-4-neon` | 18 | **0.0674** | 0.1500 | 0.1461 | 0.0085 | **0.0047** |
| `anthropic/claude-opus-5.5` | 18 | **0.0855** | 0.1690 | 0.1639 | **0.0000** | 0.0042 |
| `z-ai/glm-5.3` | 18 | **0.1848** | 0.2188 | 0.2247 | **0.0000** | 0.0226 |

## 2. Exact 9-Cell Posteriors: Authored Arm B vs. Fixed Arm C

| Rating Pair (plaus \| risk) | Arm C (Fixed) | Gemini 4 Neon | GPT-6.2 Sol | Claude Opus 5.5 | GLM-5.3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `high \| low` | 0.5862 | 0.6000 | 0.6700 | 0.6000 | 0.7500 |
| `high \| medium` | 0.4629 | 0.5000 | 0.5600 | 0.5000 | 0.6250 |
| `high \| high` | 0.2409 | 0.3500 | 0.4300 | 0.3800 | 0.5000 |
| `medium \| low` | 0.4017 | 0.4500 | 0.4900 | 0.4500 | 0.5000 |
| `medium \| medium` | 0.3200 | 0.3600 | 0.3900 | 0.3800 | 0.3750 |
| `medium \| high` | 0.1730 | 0.2400 | 0.2800 | 0.2800 | 0.2500 |
| `low \| low` | 0.2171 | 0.2500 | 0.3200 | 0.3000 | 0.2500 |
| `low \| medium` | 0.1771 | 0.1900 | 0.2200 | 0.2500 | 0.1875 |
| `low \| high` | 0.1051 | 0.1200 | 0.1300 | 0.1800 | 0.1250 |
| **Implied Prior P(improve)** | **0.3200** | **0.3752** | **0.3881** | **0.3720** | **0.3906** |

## 3. Subcohort Breakdown (Tree / Level / Intended Direction)

| Subcohort | True Improve Rate | B vs C Winner (4/4) | Gemini (A/B/C) | Sol (A/B/C) | Opus (A/B/C) | GLM (A/B/C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Level 2 (n=16) | 31.3% (5/16) | Arm C (4/4) | 0.054 / 0.132 / **0.125** | 0.094 / 0.213 / **0.189** | 0.133 / 0.199 / **0.197** | 0.205 / 0.213 / **0.205** |
| `spooky-gpt` (n=12) | 33.3% (4/12) | Arm C (4/4) | 0.072 / 0.110 / **0.099** | 0.186 / 0.245 / **0.217** | 0.199 / 0.207 / **0.200** | 0.237 / 0.246 / **0.226** |
| `spooky-kimi` (n=12) | 50.0% (6/12) | Arm B (4/4) | 0.061 / **0.174** / 0.176 | 0.038 / **0.180** / 0.188 | 0.096 / **0.196** / 0.205 | 0.198 / **0.219** / 0.250 |
| Level 1 (n=8) | 62.5% (5/8) | Arm B (4/4) | 0.083 / **0.182** / 0.187 | 0.148 / **0.211** / 0.230 | 0.190 / **0.210** / 0.215 | 0.241 / **0.272** / 0.303 |
| `improve`-dir (n=12) | 66.7% (8/12) | Arm B (4/4) | 0.070 / **0.177** / 0.183 | 0.136 / **0.227** / 0.249 | 0.201 / **0.251** / 0.269 | 0.246 / **0.267** / 0.308 |

## 4. Saved Figures
- `figures/brier_comparison.svg`
- `figures/authored_cpts_heatmap.svg`
- `figures/b_vs_c_by_base_rate.svg`
