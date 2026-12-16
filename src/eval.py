"""Exact rational evaluation metrics (Brier, BSS, tie-averaged Regret@3).

Works directly on both Study 1 (results/study1_spooky) and Study 2 (results/study2_leaf).
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import json
from math import comb
from pathlib import Path
from typing import Any


def _load_outcomes(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in data["rows"]:
        parent_ll = Fraction(str(row["parent_log_loss"]))
        new_ll = Fraction(str(row["new_log_loss"]))
        gain = parent_ll - new_ll
        out[row["candidate_id"]] = {
            "gain": gain,
            "improved": 1 if gain > 0 else 0,
            "prompted_direction": row.get("prompted_direction"),
        }
    return out


def _prob(arm_dict: dict[str, Any]) -> Fraction | None:
    if arm_dict.get("status") != "ok" or arm_dict.get("p_exact") is None:
        return None
    return Fraction(str(arm_dict["p_exact"]))


def exact_brier(pairs: list[tuple[Fraction, int]]) -> Fraction:
    """Exact rational mean squared error (Brier score)."""
    return sum(((p - y) ** 2 for p, y in pairs), Fraction(0)) / len(pairs)


def brier_skill_score(brier_val: Fraction, base_rate: Fraction) -> float:
    """Higher-is-better Brier Skill Score: 1 - Brier / (p * (1 - p))."""
    ref = base_rate * (1 - base_rate)
    return float(1 - brier_val / ref) if ref > 0 else 0.0


def exact_regret_at_k(items: list[tuple[Fraction, Fraction]], k: int = 3) -> Fraction:
    """Exact uniform tie-averaged top-k best-gain regret: max(gain) - E[max_{i in top_k} gain_i].

    If q slots remain among m candidates tied at the top-k cutoff, the exact CDF
    P(max_gain <= g) = C(#{tied gains <= g}, q) / C(m, q) whenever every fixed pick <= g.
    """
    if not items:
        return Fraction(0)
    k = min(k, len(items))
    ranked = sorted(items, key=lambda x: x[0], reverse=True)
    cutoff = ranked[k - 1][0]
    fixed = [g for p, g in ranked if p > cutoff]
    tied = [g for p, g in ranked if p == cutoff]
    q, m = k - len(fixed), len(tied)
    denom = comb(m, q)
    prev_cdf = Fraction(0)
    expected_best = Fraction(0)
    for g in sorted(set(fixed + tied)):
        if any(fg > g for fg in fixed):
            cdf = Fraction(0)
        else:
            below = sum(1 for tg in tied if tg <= g)
            cdf = Fraction(comb(below, q), denom) if below >= q else Fraction(0)
        expected_best += g * (cdf - prev_cdf)
        prev_cdf = cdf
    return max(g for _, g in items) - expected_best


def score_study1(run_dir: Path, outcomes_path: Path | None = None) -> dict[str, Any]:
    """Score Study 1 (Spooky, 3 arms: A, B, C) across matched, full-BC, common, and improve pools."""
    outcomes = _load_outcomes(outcomes_path or (run_dir / "holdout-outcomes.json"))
    preds = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_rate = Fraction(sum(o["improved"] for o in outcomes.values()), len(outcomes))

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in preds:
        by_model[r["model_id"]].append(r)

    # Common all-models x all-arms candidate IDs
    common_ids: set[str] | None = None
    for rows in by_model.values():
        valid = {r["candidate_id"] for r in rows if all(_prob(r["arms"][a]) is not None for a in ("A", "B", "C"))}
        common_ids = valid if common_ids is None else (common_ids & valid)
    common_ids = common_ids or set()

    summary: dict[str, Any] = {
        "study": "study1_spooky",
        "pool_size": len(outcomes),
        "base_rate": float(base_rate),
        "common_n": len(common_ids),
        "models": {},
    }

    for mid, rows in by_model.items():
        matched = [r for r in rows if all(_prob(r["arms"][a]) is not None for a in ("A", "B", "C"))]
        full_bc = [r for r in rows if all(_prob(r["arms"][a]) is not None for a in ("B", "C"))]
        common = [r for r in matched if r["candidate_id"] in common_ids]
        improve = [r for r in matched if outcomes[r["candidate_id"]]["prompted_direction"] == "improve"]

        def _metrics(subset: list[dict[str, Any]], arms: tuple[str, ...]) -> dict[str, Any]:
            res: dict[str, Any] = {"n": len(subset)}
            for a in arms:
                pairs = [(_prob(r["arms"][a]), outcomes[r["candidate_id"]]["improved"]) for r in subset]
                gains = [(_prob(r["arms"][a]), outcomes[r["candidate_id"]]["gain"]) for r in subset]
                b = exact_brier(pairs)
                res[a] = {
                    "brier": round(float(b), 4),
                    "bss": round(brier_skill_score(b, base_rate), 4),
                    "regret3": round(float(exact_regret_at_k(gains, 3)), 4),
                }
            return res

        summary["models"][mid] = {
            "matched": _metrics(matched, ("A", "B", "C")),
            "full_bc": _metrics(full_bc, ("B", "C")),
            "common": _metrics(common, ("A", "B", "C")),
            "improve_subset": _metrics(improve, ("A", "B", "C")),
        }
    return summary


def score_study2(run_dir: Path, outcomes_path: Path | None = None) -> dict[str, Any]:
    """Score Study 2 (Leaf Sequential MSA, 4 arms: A1, A2, B1, B2) on Level-2 primary and full pools."""
    outcomes = _load_outcomes(outcomes_path or (run_dir / "holdout-outcomes.json"))
    preds = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    l2_ids = {r["candidate_id"] for r in preds if r.get("level") == 2}
    l2_base = Fraction(sum(outcomes[cid]["improved"] for cid in l2_ids), len(l2_ids))

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in preds:
        by_model[r["model_id"]].append(r)

    summary: dict[str, Any] = {
        "study": "study2_leaf",
        "level2_n": len(l2_ids),
        "level2_base_rate": float(l2_base),
        "models": {},
    }

    for mid, rows in by_model.items():
        l2_rows = [r for r in rows if r.get("level") == 2]
        model_out: dict[str, Any] = {"level2": {}, "combined": {}}
        for label, subset, ref_rate in (("level2", l2_rows, l2_base), ("combined", rows, Fraction(sum(o["improved"] for o in outcomes.values()), len(outcomes)))):
            for arm in ("A1", "A2", "B1", "B2"):
                valid = [r for r in subset if _prob(r["arms"][arm]) is not None]
                if not valid:
                    model_out[label][arm] = {"n": 0, "status": "failed"}
                    continue
                pairs = [(_prob(r["arms"][arm]), outcomes[r["candidate_id"]]["improved"]) for r in valid]
                gains = [(_prob(r["arms"][arm]), outcomes[r["candidate_id"]]["gain"]) for r in valid]
                b = exact_brier(pairs)
                model_out[label][arm] = {
                    "n": len(valid),
                    "brier": round(float(b), 4),
                    "bss": round(brier_skill_score(b, ref_rate), 4),
                    "regret3": round(float(exact_regret_at_k(gains, 3)), 4),
                }
        summary["models"][mid] = model_out
    return summary


def format_study1_table(summary: dict[str, Any]) -> str:
    lines = [
        f"Study 1 (Spooky, n={summary['pool_size']}, base rate={summary['base_rate']:.3f}, common n={summary['common_n']})",
        f"{'Model':28s} {'n':>5s}  {'A Brier':>8s} {'B Brier':>8s} {'C Brier':>8s}  {'A Reg@3':>8s} {'B/C Reg@3':>9s}  {'Common A':>8s}",
        "-" * 92,
    ]
    for mid, m in summary["models"].items():
        ma, co = m["matched"], m["common"]
        lines.append(
            f"{mid:28s} {ma['n']:2d}/24  {ma['A']['brier']:8.4f} {ma['B']['brier']:8.4f} {ma['C']['brier']:8.4f}  "
            f"{ma['A']['regret3']:8.4f} {ma['B']['regret3']:9.4f}  {co['A']['brier']:8.4f}"
        )
    return "\n".join(lines)


def format_study2_table(summary: dict[str, Any]) -> str:
    lines = [
        f"Study 2 (Leaf Unseen Level-2, n={summary['level2_n']}, base rate={summary['level2_base_rate']:.3f})",
        f"{'Model':28s} {'A1':>8s} {'A2':>8s} {'B1':>8s} {'B2':>8s}  {'A2 Reg@3':>8s} {'B2 Reg@3':>8s}",
        "-" * 86,
    ]
    for mid, m in summary["models"].items():
        l2 = m["level2"]
        f = lambda arm, key: f"{l2[arm][key]:8.4f}" if l2[arm]["n"] > 0 else f"{'FAIL':>8s}"
        lines.append(
            f"{mid:28s} {f('A1','brier')} {f('A2','brier')} {f('B1','brier')} {f('B2','brier')}  "
            f"{f('A2','regret3')} {f('B2','regret3')}"
        )
    return "\n".join(lines)
