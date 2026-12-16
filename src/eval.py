"""Exact evaluation metrics for Study 1 (Spooky) and Study 2 (Leaf).

Computes three simple metrics using exact Fraction arithmetic:
1. Brier score: mean squared error of predicted probability vs. 0/1 improvement (lower is better).
2. Brier Skill Score (BSS): 1 - Brier / Brier_constant_baseline (higher is better; 0% = constant guess).
3. Regret@3: how much realized log-loss gain we lose by picking the top-3 predicted ideas
   instead of the single best idea (averaged uniformly across probability ties).
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import json
from math import comb
from pathlib import Path
from typing import Any


def load_outcomes(path: Path) -> dict[str, dict[str, Any]]:
    """Load ground-truth holdout outcomes and compute paired gain = parent_loss - new_loss."""
    data = json.loads(path.read_text(encoding="utf-8"))
    outcomes: dict[str, dict[str, Any]] = {}
    for row in data["rows"]:
        gain = Fraction(str(row["parent_log_loss"])) - Fraction(str(row["new_log_loss"]))
        outcomes[row["candidate_id"]] = {
            "gain": gain,
            "improved": 1 if gain > 0 else 0,
            "prompted_direction": row.get("prompted_direction"),
        }
    return outcomes


def _get_prob(arm_data: dict[str, Any]) -> Fraction | None:
    """Return exact predicted probability if the arm succeeded, else None."""
    if arm_data.get("status") != "ok" or arm_data.get("p_exact") is None:
        return None
    return Fraction(str(arm_data["p_exact"]))


def exact_brier(pairs: list[tuple[Fraction, int]]) -> Fraction:
    """Mean squared error: average of (predicted_p - actual_y)^2."""
    return sum(((p - y) ** 2 for p, y in pairs), Fraction(0)) / len(pairs)


def brier_skill_score(brier_val: Fraction, base_rate: Fraction) -> float:
    """Skill relative to guessing the constant base rate every time (higher = better)."""
    baseline = base_rate * (1 - base_rate)
    return float(1 - brier_val / baseline) if baseline > 0 else 0.0


def exact_regret_at_k(items: list[tuple[Fraction, Fraction]], k: int = 3) -> Fraction:
    """Exact tie-averaged Regret@k = best_possible_gain - E[best gain in top-k picks].

    Candidates strictly above the k-th probability are always picked (`fixed`).
    Remaining slots (`q`) are chosen uniformly at random from candidates tied at the
    k-th probability (`tied`), computed exactly via the CDF of the maximum.
    """
    if not items:
        return Fraction(0)
    k = min(k, len(items))
    ranked = sorted(items, key=lambda pair: pair[0], reverse=True)
    cutoff = ranked[k - 1][0]

    fixed_gains = [g for p, g in ranked if p > cutoff]
    tied_gains = [g for p, g in ranked if p == cutoff]
    q = k - len(fixed_gains)
    total_subsets = comb(len(tied_gains), q)

    # Compute E[max gain among picked k] from its exact cumulative distribution
    prev_cdf = Fraction(0)
    expected_best = Fraction(0)
    for g in sorted(set(fixed_gains + tied_gains)):
        if any(fg > g for fg in fixed_gains):
            cdf = Fraction(0)
        else:
            count_le = sum(1 for tg in tied_gains if tg <= g)
            cdf = Fraction(comb(count_le, q), total_subsets) if count_le >= q else Fraction(0)
        expected_best += g * (cdf - prev_cdf)
        prev_cdf = cdf

    oracle_best = max(g for _, g in items)
    return oracle_best - expected_best


def _score_arm(rows: list[dict[str, Any]], outcomes: dict[str, dict[str, Any]], arm: str, base_rate: Fraction) -> dict[str, Any]:
    """Compute Brier, BSS, and Regret@3 for one arm on a list of prediction rows."""
    valid = [r for r in rows if _get_prob(r["arms"][arm]) is not None]
    if not valid:
        return {"n": 0, "status": "failed"}

    pairs = [(_get_prob(r["arms"][arm]), outcomes[r["candidate_id"]]["improved"]) for r in valid]
    gains = [(_get_prob(r["arms"][arm]), outcomes[r["candidate_id"]]["gain"]) for r in valid]
    b = exact_brier(pairs)
    return {
        "n": len(valid),
        "brier": round(float(b), 4),
        "bss": round(brier_skill_score(b, base_rate), 4),
        "regret3": round(float(exact_regret_at_k(gains, k=3)), 4),
    }


def score_study1(run_dir: Path, outcomes_path: Path | None = None) -> dict[str, Any]:
    """Score Study 1 (Spooky, 3 arms: A, B, C) and return per-model metrics."""
    outcomes = load_outcomes(outcomes_path or (run_dir / "holdout-outcomes.json"))
    preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    base_rate = Fraction(sum(o["improved"] for o in outcomes.values()), len(outcomes))

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in preds:
        by_model[row["model_id"]].append(row)

    # Find candidates where ALL 4 models succeeded on ALL 3 arms (fair common pool)
    common_ids: set[str] | None = None
    for rows in by_model.values():
        ok_ids = {r["candidate_id"] for r in rows if all(_get_prob(r["arms"][a]) is not None for a in ("A", "B", "C"))}
        common_ids = ok_ids if common_ids is None else (common_ids & ok_ids)
    common_ids = common_ids or set()

    models_out: dict[str, Any] = {}
    for model_id, rows in by_model.items():
        matched = [r for r in rows if all(_get_prob(r["arms"][a]) is not None for a in ("A", "B", "C"))]
        common = [r for r in matched if r["candidate_id"] in common_ids]
        models_out[model_id] = {
            "n": len(matched),
            "A": _score_arm(matched, outcomes, "A", base_rate),
            "B": _score_arm(matched, outcomes, "B", base_rate),
            "C": _score_arm(matched, outcomes, "C", base_rate),
            "common_A": _score_arm(common, outcomes, "A", base_rate),
        }

    return {"pool_size": len(outcomes), "base_rate": float(base_rate), "common_n": len(common_ids), "models": models_out}


def score_study2(run_dir: Path, outcomes_path: Path | None = None) -> dict[str, Any]:
    """Score Study 2 (Leaf, 4 arms: A1, A2, B1, B2) on the unseen Level-2 holdout pool."""
    outcomes = load_outcomes(outcomes_path or (run_dir / "holdout-outcomes.json"))
    preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    l2_ids = {r["candidate_id"] for r in preds if r.get("level") == 2}
    l2_base = Fraction(sum(outcomes[cid]["improved"] for cid in l2_ids), len(l2_ids))

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in preds:
        if row.get("level") == 2:
            by_model[row["model_id"]].append(row)

    models_out = {
        model_id: {arm: _score_arm(rows, outcomes, arm, l2_base) for arm in ("A1", "A2", "B1", "B2")}
        for model_id, rows in by_model.items()
    }
    return {"level2_n": len(l2_ids), "level2_base_rate": float(l2_base), "models": models_out}


def print_study1_table(summary: dict[str, Any]) -> None:
    print(f"Study 1 (Spooky, n={summary['pool_size']}, base rate={summary['base_rate']:.3f}, common n={summary['common_n']})")
    print(f"{'Model':28s} {'n':>5s}  {'A Brier':>8s} {'B Brier':>8s} {'C Brier':>8s}  {'A Reg@3':>8s} {'B/C Reg@3':>9s}  {'Common A':>8s}")
    print("-" * 92)
    for mid, m in summary["models"].items():
        print(
            f"{mid:28s} {m['n']:2d}/24  {m['A']['brier']:8.4f} {m['B']['brier']:8.4f} {m['C']['brier']:8.4f}  "
            f"{m['A']['regret3']:8.4f} {m['B']['regret3']:9.4f}  {m['common_A']['brier']:8.4f}"
        )


def print_study2_table(summary: dict[str, Any]) -> None:
    print(f"Study 2 (Leaf Unseen Level-2, n={summary['level2_n']}, base rate={summary['level2_base_rate']:.3f})")
    print(f"{'Model':28s} {'A1':>8s} {'A2':>8s} {'B1':>8s} {'B2':>8s}  {'A2 Reg@3':>8s} {'B2 Reg@3':>8s}")
    print("-" * 86)
    for mid, m in summary["models"].items():
        fmt = lambda arm, k: f"{m[arm][k]:8.4f}" if m[arm]["n"] > 0 else f"{'FAIL':>8s}"
        print(f"{mid:28s} {fmt('A1','brier')} {fmt('A2','brier')} {fmt('B1','brier')} {fmt('B2','brier')}  {fmt('A2','regret3')} {fmt('B2','regret3')}")
