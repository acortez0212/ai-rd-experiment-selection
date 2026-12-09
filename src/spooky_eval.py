"""Evaluation only: paired log-loss outcomes, coverage, Brier and exact ties."""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import comb
from spooky_data import require

ARMS = ("A", "B", "C")
RATINGS = ("low", "medium", "high")


def number(value):
    require(type(value) in (str, int, float, Decimal), "invalid numeric type")
    try:
        d = Decimal(str(value))
        require(d.is_finite(), "nonfinite evaluation value")
        return Fraction(d)
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise ValueError("invalid evaluation value") from exc


def shown(value):
    return {"exact": str(value), "value": float(value)}


def tie_averaged_top_k(probabilities, gains, k=3):
    """Uniform averaging over boundary-tie subsets, using the exact max CDF.

    If q slots remain among m tied candidates, P(max<=g) equals
    C(number of tied gains<=g,q)/C(m,q), provided every fixed pick's gain<=g.
    This is algebraically identical to averaging all C(m,q) subsets, without
    enumerating them. All arithmetic is rational, including negative gains.
    """
    require(set(probabilities) == set(gains) and bool(gains), "invalid selection pool")
    require(type(k) is int and k > 0, "invalid k")
    requested_k = k
    k = min(k, len(gains))
    ranked = sorted(probabilities, key=lambda key: (-probabilities[key], key))
    cutoff = probabilities[ranked[k-1]]
    fixed = [key for key in ranked if probabilities[key] > cutoff]
    tied = [key for key in ranked if probabilities[key] == cutoff]
    q, m = k - len(fixed), len(tied)
    denominator = comb(m, q)
    previous = Fraction(0)
    expected_best = Fraction(0)
    for gain in sorted({gains[key] for key in fixed + tied}):
        if any(gains[key] > gain for key in fixed):
            cdf = Fraction(0)
        else:
            below = sum(gains[key] <= gain for key in tied)
            cdf = Fraction(comb(below, q), denominator) if below >= q else Fraction(0)
        expected_best += gain * (cdf - previous)
        previous = cdf
    require(previous == 1, "selection distribution failed to normalize")
    counts = Counter(probabilities.values())
    return {"requested_k": requested_k, "effective_k": k, "pool_size": len(gains),
            "expected_best_gain": shown(expected_best), f"regret_at_{requested_k}": shown(max(gains.values()) - expected_best),
            "oracle_best_gain": shown(max(gains.values())), "boundary_tie_size": m, "boundary_slots": q,
            "boundary_is_partial_tie": m > q, "uniform_boundary_subsets": denominator,
            "distinct_probabilities": len(counts), "tied_candidates": sum(n for n in counts.values() if n > 1),
            "probability_group_counts": {str(p): n for p, n in sorted(counts.items(), reverse=True)}}


def _pool_metrics(rows, outcomes, ids, arm):
    if not ids:
        return None
    probabilities = {key: Fraction(rows[key]["arms"][arm]["p_exact"]) for key in ids}
    gains = {key: outcomes[key]["gain"] for key in ids}
    brier = sum((probabilities[key] - int(gains[key] > 0)) ** 2 for key in ids) / len(ids)
    return {"n": len(ids), "brier": shown(brier), "selection": tie_averaged_top_k(probabilities, gains)}


def score(predictions, outcome_rows, model_ids, candidate_ids):
    require(len(set(model_ids)) == len(model_ids) and len(set(candidate_ids)) == len(candidate_ids), "duplicate manifest identifiers")
    require(bool(model_ids) and bool(candidate_ids), "empty frozen prediction pool")
    outcomes = {}
    for row in outcome_rows:
        require(set(row) == {"candidate_id", "parent_log_loss", "new_log_loss", "prompted_direction"}, "unexpected outcome keys")
        key = row["candidate_id"]
        require(key not in outcomes and key in candidate_ids, "duplicate or out-of-pool outcome")
        before, after = number(row["parent_log_loss"]), number(row["new_log_loss"])
        require(before >= 0 and after >= 0, "negative log loss")
        require(row["prompted_direction"] in ("improve", "worsen", None), "invalid evaluation-only direction")
        outcomes[key] = {"gain": before - after, "direction": row["prompted_direction"]}
    require(set(outcomes) == set(candidate_ids), "missing outcomes; never silently drop them")
    grouped = {model: {} for model in model_ids}
    for row in predictions:
        model, key = row["model_id"], row["candidate_id"]
        require(model in grouped and key in candidate_ids and key not in grouped[model], "duplicate or unknown prediction")
        require(set(row["arms"]) == set(ARMS), "missing arm status")
        for arm in ARMS:
            result = row["arms"][arm]
            require(result.get("status") in ("ok", "failed"), "invalid arm status")
            if result["status"] == "ok":
                require(type(result.get("p_exact")) is str and len(result["p_exact"]) <= 200, "invalid exact prediction")
                p = Fraction(result["p_exact"])
                require(0 <= p <= 1, "out-of-range prediction")
            else:
                require("p_exact" not in result, "failed arm cannot carry a substitute forecast")
        grouped[model][key] = row
    require(all(set(rows) == set(candidate_ids) for rows in grouped.values()), "missing prediction rows; record explicit failures")
    matched = {model: {key for key, row in rows.items() if all(row["arms"][arm]["status"] == "ok" for arm in ARMS)} for model, rows in grouped.items()}
    common = set.intersection(*matched.values())
    output = {"prediction_pool_size": len(candidate_ids), "common_all_models_all_arms_n": len(common), "models": {},
              "metric_interpretation": "Brier scores probability of any positive gain; top-3 regret evaluates observed gain magnitude and is descriptive.",
              "tie_policy": "Uniform exact averaging over boundary-tie subsets; applied identically to A, B and C."}
    for model, rows in grouped.items():
        buckets = {f"{p}|{r}": 0 for p in RATINGS for r in RATINGS}
        for row in rows.values():
            ratings = row.get("ratings")
            if ratings is not None:
                require(set(ratings) == {"plausibility", "execution_risk"} and all(v in RATINGS for v in ratings.values()), "invalid saved ratings")
                buckets[f"{ratings['plausibility']}|{ratings['execution_risk']}"] += 1
        result = {"requested_n": len(candidate_ids), "matched_all_arms_n": len(matched[model]), "rating_bucket_counts": buckets,
                  "arms": {}, "improve_direction_subset": {"descriptive_only": True, "arms": {}}}
        subset = {key for key in candidate_ids if outcomes[key]["direction"] == "improve"}
        result["improve_direction_subset"]["eligible_n"] = len(subset)
        for arm in ARMS:
            valid = {key for key, row in rows.items() if row["arms"][arm]["status"] == "ok"}
            result["arms"][arm] = {"valid_n": len(valid), "failed_n": len(candidate_ids) - len(valid),
                "own_valid_pool": _pool_metrics(rows, outcomes, valid, arm),
                "matched_all_arms_pool": _pool_metrics(rows, outcomes, matched[model], arm),
                "common_all_models_pool": _pool_metrics(rows, outcomes, common, arm)}
            result["improve_direction_subset"]["arms"][arm] = {
                "valid_n": len(valid & subset), "matched_n": len(matched[model] & subset),
                "matched_pool": _pool_metrics(rows, outcomes, matched[model] & subset, arm)}
        output["models"][model] = result
    return output
