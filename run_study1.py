#!/usr/bin/env python3
"""Study 1 (Spooky): Fixed-Variable Authored Bayesian Networks vs. Direct Forecasting.

Commands:
  python3 run_study1.py prepare --out runs/study1-prepared
  python3 run_study1.py check-models
  python3 run_study1.py run --prepared runs/study1-prepared --out runs/study1-live --split holdout
  python3 run_study1.py reveal --prepared runs/study1-prepared --run runs/study1-live
  python3 run_study1.py score --run results/study1_spooky
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bn import BNError, BayesianNetwork, TERTIARY_STATES, arm_c_network, infer, parse_bn
from src.data import export_holdout_outcomes, prepare_task, read_json, read_jsonl, write_json, write_jsonl
from src.eval import format_study1_table, score_study1
from src.llm import LLMError, OpenRouterClient, check_models


def _parse_direct(raw: str) -> Fraction:
    obj = json.loads(raw)
    if set(obj.keys()) != {"probability"}:
        raise ValueError("expected only {'probability'}")
    p = Fraction(str(obj["probability"]))
    if not (0 <= p <= 1):
        raise ValueError("probability out of [0, 1]")
    return p


def _parse_ratings(raw: str) -> dict[str, str]:
    obj = json.loads(raw)
    if set(obj.keys()) != {"plausibility", "execution_risk"}:
        raise ValueError("expected plausibility and execution_risk")
    for k in ("plausibility", "execution_risk"):
        if obj[k] not in TERTIARY_STATES:
            raise ValueError(f"invalid rating for {k}: {obj[k]!r}")
    return obj


def _author_bn(client: OpenRouterClient, model_id: str, cfg: dict[str, Any], max_attempts: int) -> tuple[BayesianNetwork | None, str | None]:
    """Author one reusable Study 1 BN (1 initial attempt + at most 1 validator-only repair)."""
    sys_prompt = cfg["system_prompt"]
    payload: dict[str, Any] = {
        "instruction": cfg["prompts"]["author"],
        "json_contract": cfg["prompts"]["author_contract"],
        "rubric": cfg["rubric"],
    }
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            text, _ = client.call(model_id, sys_prompt, payload)
            return parse_bn(text, expected_task="spooky", schema_version=1), text
        except (BNError, LLMError) as exc:
            last_err = str(exc)
            payload = {
                "instruction": cfg["prompts"]["author_repair"],
                "validation_error": last_err,
                "json_contract": cfg["prompts"]["author_contract"],
            }
    return None, None


def run_live(prepared_dir: Path, out_dir: Path, split: str) -> None:
    models_cfg = read_json(ROOT / "config/models.json")
    s1_cfg = read_json(ROOT / "config/study1.json")
    enabled = [m["model_id"] for m in models_cfg["models"] if m.get("enabled")]
    if not enabled:
        raise SystemExit("No models enabled in config/models.json (enable models and network_enabled=true to run live).")

    client = OpenRouterClient(models_cfg, root=ROOT)
    arm_c = arm_c_network(s1_cfg)
    candidates = read_jsonl(prepared_dir / f"{split}.inputs.jsonl")
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []

    for idx, model_id in enumerate(enabled):
        arm_b, raw_bn = _author_bn(client, model_id, s1_cfg, models_cfg["retries"]["authorship_attempts"])
        if raw_bn is not None:
            write_json(out_dir / f"authored-{idx:02d}.freeze.json", {"model_id": model_id, "text": raw_bn})

        for row in candidates:
            cid = row["candidate_id"]
            # Arm A: direct forecast
            try:
                raw_a, _ = client.call(model_id, s1_cfg["system_prompt"], {"instruction": s1_cfg["prompts"]["direct"], "candidate": row["payload"]})
                arm_a_res = {"status": "ok", "p_exact": str(_parse_direct(raw_a))}
            except Exception as exc:
                arm_a_res = {"status": "failed", "error": str(exc)}

            # Shared rating call for Arms B and C
            try:
                raw_r, _ = client.call(model_id, s1_cfg["system_prompt"], {"instruction": s1_cfg["prompts"]["ratings"], "rubric": s1_cfg["rubric"], "candidate": row["payload"]})
                ratings = _parse_ratings(raw_r)
                p_c, _ = infer(arm_c, ratings)
                arm_c_res = {"status": "ok", "p_exact": str(p_c)}
                if arm_b is not None:
                    p_b, _ = infer(arm_b, ratings)
                    arm_b_res = {"status": "ok", "p_exact": str(p_b)}
                else:
                    arm_b_res = {"status": "failed", "error": "authorship_failed"}
            except Exception as exc:
                ratings = None
                arm_b_res = {"status": "failed", "error": str(exc)}
                arm_c_res = {"status": "failed", "error": str(exc)}

            predictions.append({
                "model_id": model_id,
                "candidate_id": cid,
                "split": split,
                "ratings": ratings,
                "arms": {"A": arm_a_res, "B": arm_b_res, "C": arm_c_res},
            })

    write_jsonl(out_dir / "predictions.jsonl", predictions)
    print(json.dumps({"stage": "study1-live", "predictions": len(predictions), "calls": client.calls, "cost_usd": str(client.total_cost)}))


def main() -> None:
    p = argparse.ArgumentParser(description="Study 1 (Spooky) CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="Prepare blind Spooky inputs from vendor/EV-estimation")
    sp.add_argument("--vendor", default="vendor/EV-estimation")
    sp.add_argument("--out", default="runs/study-prepared-v1")

    sub.add_parser("check-models", help="Check model availability and pricing on OpenRouter ($0)")

    sr = sub.add_parser("run", help="Run live Study 1 evaluation")
    sr.add_argument("--prepared", required=True)
    sr.add_argument("--out", required=True)
    sr.add_argument("--split", choices=["development", "holdout"], default="holdout")

    sv = sub.add_parser("reveal", help="Export holdout outcomes after complete prediction grid")
    sv.add_argument("--prepared", required=True)
    sv.add_argument("--run", required=True)
    sv.add_argument("--vendor", default="vendor/EV-estimation")

    ss = sub.add_parser("score", help="Score a completed Study 1 run directory")
    ss.add_argument("--run", default="results/study1_spooky")
    ss.add_argument("--outcomes", default=None)

    args = p.parse_args()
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
        run_dir = ROOT / args.run
        outcomes_path = (ROOT / args.outcomes) if args.outcomes else None
        summary = score_study1(run_dir, outcomes_path)
        print(format_study1_table(summary))


if __name__ == "__main__":
    main()
