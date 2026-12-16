#!/usr/bin/env python3
"""Study 1 (Spooky): Fixed-Variable Authored Bayesian Networks vs. Direct Forecasting.

How Study 1 works:
  1. prepare: Build blind Spooky inputs (proposal + parent train.py only, scores masked).
  2. run: For each model,
       - Arm B: Author ONE reusable Bayesian network over (plausibility, execution_risk).
       - Arm A: Predict P(improve) directly for each blind candidate.
       - Shared rating call: Rate each candidate's (plausibility, execution_risk) in {low, medium, high}.
       - Compute exact Arm B (model's BN) and Arm C (fixed human baseline BN) posteriors on those ratings.
  3. reveal: Export ground-truth holdout outcomes once all 24 candidates are predicted.
  4. score: Print exact Brier scores and tie-averaged Regret@3.

Examples:
  python3 run_study1.py score --run results/study1_spooky
  python3 run_study1.py check-models
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any

# Ensure local src/ imports work even when invoked with `python3 -I`
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bn import BNError, BayesianNetwork, TERTIARY_STATES, arm_c_network, infer, parse_bn
from src.data import export_holdout_outcomes, prepare_task, read_json, read_jsonl, write_json, write_jsonl
from src.eval import print_study1_table, score_study1
from src.llm import LLMError, OpenRouterClient, check_models


def parse_direct_probability(raw: str) -> Fraction:
    """Parse {"probability": x} into an exact Fraction in [0, 1]."""
    obj = json.loads(raw)
    if set(obj.keys()) != {"probability"}:
        raise ValueError("expected JSON with only {'probability'}")
    p = Fraction(str(obj["probability"]))
    if not (0 <= p <= 1):
        raise ValueError(f"probability {p} out of [0, 1]")
    return p


def parse_two_ratings(raw: str) -> dict[str, str]:
    """Parse {"plausibility": ..., "execution_risk": ...} in {low, medium, high}."""
    obj = json.loads(raw)
    if set(obj.keys()) != {"plausibility", "execution_risk"}:
        raise ValueError("expected exactly plausibility and execution_risk")
    for field in ("plausibility", "execution_risk"):
        if obj[field] not in TERTIARY_STATES:
            raise ValueError(f"invalid {field}: {obj[field]!r}")
    return obj


def author_study1_bn(client: OpenRouterClient, model_id: str, cfg: dict[str, Any], max_attempts: int) -> tuple[BayesianNetwork | None, str | None]:
    """Ask the model to author one reusable Study 1 BN (with at most 1 validator-only repair)."""
    payload: dict[str, Any] = {
        "instruction": cfg["prompts"]["author"],
        "json_contract": cfg["prompts"]["author_contract"],
        "rubric": cfg["rubric"],
    }
    for _ in range(max_attempts):
        try:
            text = client.call(model_id, cfg["system_prompt"], payload)
            return parse_bn(text, expected_task="spooky", schema_version=1), text
        except (BNError, LLMError) as exc:
            # On validation error, send ONLY the error message back for a repair attempt
            payload = {
                "instruction": cfg["prompts"]["author_repair"],
                "validation_error": str(exc),
                "json_contract": cfg["prompts"]["author_contract"],
            }
    return None, None


def run_live(prepared_dir: Path, out_dir: Path, split: str) -> None:
    """Run all enabled models across Arms A, B, and C on a prepared blind split."""
    models_cfg = read_json(ROOT / "config/models.json")
    cfg = read_json(ROOT / "config/study1.json")
    enabled_models = [m["model_id"] for m in models_cfg["models"] if m.get("enabled")]
    if not enabled_models:
        raise SystemExit("No models enabled in config/models.json (enable models and network_enabled=true to run live).")

    client = OpenRouterClient(models_cfg, root=ROOT)
    arm_c = arm_c_network(cfg)
    candidates = read_jsonl(prepared_dir / f"{split}.inputs.jsonl")
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []

    for idx, model_id in enumerate(enabled_models):
        # Step 1: Author and freeze this model's reusable Arm B Bayesian network before seeing candidates
        arm_b, raw_bn = author_study1_bn(client, model_id, cfg, models_cfg["retries"]["authorship_attempts"])
        if raw_bn is not None:
            write_json(out_dir / f"authored-{idx:02d}.freeze.json", {"model_id": model_id, "text": raw_bn})

        for row in candidates:
            # Step 2: Arm A — direct forecast from blind proposal + parent train.py
            try:
                raw_a = client.call(model_id, cfg["system_prompt"], {"instruction": cfg["prompts"]["direct"], "candidate": row["payload"]})
                arm_a = {"status": "ok", "p_exact": str(parse_direct_probability(raw_a))}
            except Exception as exc:
                arm_a = {"status": "failed", "error": str(exc)}

            # Step 3: Shared rating call -> exact inference in Arm B (authored) and Arm C (fixed)
            try:
                raw_r = client.call(model_id, cfg["system_prompt"], {"instruction": cfg["prompts"]["ratings"], "rubric": cfg["rubric"], "candidate": row["payload"]})
                ratings = parse_two_ratings(raw_r)
                p_c, _ = infer(arm_c, ratings)
                arm_c_out = {"status": "ok", "p_exact": str(p_c)}
                if arm_b is not None:
                    p_b, _ = infer(arm_b, ratings)
                    arm_b_out = {"status": "ok", "p_exact": str(p_b)}
                else:
                    arm_b_out = {"status": "failed", "error": "authorship_failed"}
            except Exception as exc:
                ratings = None
                arm_b_out = {"status": "failed", "error": str(exc)}
                arm_c_out = {"status": "failed", "error": str(exc)}

            predictions.append({
                "model_id": model_id,
                "candidate_id": row["candidate_id"],
                "split": split,
                "ratings": ratings,
                "arms": {"A": arm_a, "B": arm_b_out, "C": arm_c_out},
            })

    write_jsonl(out_dir / "predictions.jsonl", predictions)
    print(json.dumps({"stage": "study1", "predictions": len(predictions), "calls": client.calls, "cost_usd": str(client.total_cost)}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 1 (Spooky) CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare blind Spooky inputs from vendor/EV-estimation")
    p_prep.add_argument("--vendor", default="vendor/EV-estimation")
    p_prep.add_argument("--out", default="runs/study-prepared-v1")

    sub.add_parser("check-models", help="Check model availability and pricing on OpenRouter ($0)")

    p_run = sub.add_parser("run", help="Run live Study 1 evaluation")
    p_run.add_argument("--prepared", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--split", choices=["development", "holdout"], default="holdout")

    p_rev = sub.add_parser("reveal", help="Export holdout outcomes after all 24 candidates are predicted")
    p_rev.add_argument("--prepared", required=True)
    p_rev.add_argument("--run", required=True)
    p_rev.add_argument("--vendor", default="vendor/EV-estimation")

    p_score = sub.add_parser("score", help="Score a completed Study 1 run directory")
    p_score.add_argument("--run", default="results/study1_spooky")
    p_score.add_argument("--outcomes", default=None)

    args = parser.parse_args()
    if args.cmd == "prepare":
        print(json.dumps(prepare_task("spooky", ROOT / args.vendor, ROOT / args.out), indent=2))
    elif args.cmd == "check-models":
        print(json.dumps(check_models(read_json(ROOT / "config/models.json")), indent=2))
    elif args.cmd == "run":
        run_live(ROOT / args.prepared, ROOT / args.out, args.split)
    elif args.cmd == "reveal":
        run_dir = ROOT / args.run
        print(json.dumps(export_holdout_outcomes(ROOT / args.prepared, run_dir, ROOT / args.vendor, run_dir / "holdout-outcomes.json"), indent=2))
    elif args.cmd == "score":
        outcomes_path = (ROOT / args.outcomes) if args.outcomes else None
        print_study1_table(score_study1(ROOT / args.run, outcomes_path))


if __name__ == "__main__":
    main()
