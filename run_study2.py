#!/usr/bin/env python3
"""Study 2 (Leaf): Sequential Model Synthesis Architecture (2x2: A1/A2 vs. B1/B2).

How Study 2 works for each model and each experimentation tree:
  1. Synthesize M_0: Read root/train.py and author a custom BN (2-4 observed variables).
  2. Steps 1..4 (Level-1): For each Level-1 proposal:
       - A1: Direct zero-shot forecast.
       - A2: Direct forecast given all previously observed Level-1 outcomes.
       - B1: Exact inference in static M_0 using model-extracted ratings.
       - B2: Exact inference in current revised M_{t-1} using the same ratings.
       - Observe the real Level-1 outcome, then revise M_{t-1} -> M_t.
  3. Level-2 (unseen primary test): Score all 8 Level-2 proposals under A1, A2 (with all 4
     Level-1 outcomes), B1 (static M_0), and B2 (final revised M_4).

Examples:
  python3 run_study2.py score --run results/study2_leaf
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any

# Ensure local src/ imports work even when invoked with `python3 -I`
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bn import BNError, BayesianNetwork, check_same_schema, infer, parse_bn
from src.data import (
    export_holdout_outcomes,
    load_level1_outcome,
    prepare_task,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from src.eval import print_study2_table, score_study2
from src.llm import LLMError, OpenRouterClient


def parse_direct_probability(raw: str) -> Fraction:
    """Parse {"probability": x} into an exact Fraction in [0, 1]."""
    obj = json.loads(raw)
    if set(obj.keys()) != {"probability"}:
        raise ValueError("expected JSON with only {'probability'}")
    p = Fraction(str(obj["probability"]))
    if not (0 <= p <= 1):
        raise ValueError(f"probability {p} out of [0, 1]")
    return p


def parse_custom_ratings(raw: str, bn: BayesianNetwork) -> dict[str, str]:
    """Check that the extracted JSON assigns a valid state to every variable in observed_schema."""
    obj = json.loads(raw)
    expected = {v["name"]: set(v["states"]) for v in bn.observed_schema}
    if set(obj.keys()) != set(expected.keys()):
        raise ValueError("extracted keys do not match observed_schema")
    for var_name, allowed in expected.items():
        if obj[var_name] not in allowed:
            raise ValueError(f"invalid state {obj[var_name]!r} for {var_name}")
    return obj


def synthesize_or_revise(
    client: OpenRouterClient,
    model_id: str,
    cfg: dict[str, Any],
    payload: dict[str, Any],
    max_attempts: int,
    base_bn: BayesianNetwork | None = None,
) -> tuple[BayesianNetwork | None, str | None]:
    """Author M_0 or revise M_{t-1} -> M_t with at most 1 validator-only repair attempt."""
    cur_payload = payload
    for _ in range(max_attempts):
        try:
            text = client.call(model_id, cfg["system_prompt"], cur_payload)
            bn = parse_bn(text, expected_task="leaf", schema_version=2)
            if base_bn is not None:
                check_same_schema(base_bn, bn)
            return bn, text
        except (BNError, LLMError) as exc:
            cur_payload = {
                "instruction": cfg["prompts"]["repair_model"],
                "validation_error": str(exc),
                "json_contract": cfg["prompts"]["json_contract"],
            }
    return None, None


def predict_candidate(
    client: OpenRouterClient,
    model_id: str,
    cfg: dict[str, Any],
    row: dict[str, Any],
    history: list[dict[str, Any]],
    m0: BayesianNetwork | None,
    active_bn: BayesianNetwork | None,
    step: int,
    split: str,
) -> tuple[dict[str, Any], dict[str, str] | None, str | None]:
    """Run all four arms (A1, A2, B1, B2) on one blind candidate."""
    sys_prompt = cfg["system_prompt"]

    # Arm A1: direct zero-shot forecast
    try:
        raw_a1 = client.call(model_id, sys_prompt, {"instruction": cfg["prompts"]["direct_zero_shot"], "candidate": row["payload"]})
        a1 = {"status": "ok", "p_exact": str(parse_direct_probability(raw_a1))}
    except Exception as exc:
        a1 = {"status": "failed", "error": str(exc)}

    # Arm A2: direct forecast with observed Level-1 history (identical to A1 when history is empty)
    if not history:
        a2 = dict(a1)
    else:
        try:
            raw_a2 = client.call(model_id, sys_prompt, {"instruction": cfg["prompts"]["direct_with_history"], "observed_level1_history": history, "candidate": row["payload"]})
            a2 = {"status": "ok", "p_exact": str(parse_direct_probability(raw_a2))}
        except Exception as exc:
            a2 = {"status": "failed", "error": str(exc)}

    # Arms B1 (static M_0) and B2 (revised M_t) using one shared feature-extraction call
    ratings = None
    if m0 is None:
        b1 = {"status": "failed", "error": "m0_failed"}
        b2 = {"status": "failed", "error": "m0_failed"}
    else:
        try:
            raw_r = client.call(model_id, sys_prompt, {"instruction": cfg["prompts"]["extract_ratings"], "observed_schema": m0.observed_schema, "candidate": row["payload"]})
            ratings = parse_custom_ratings(raw_r, m0)
            p1, _ = infer(m0, ratings)
            b1 = {"status": "ok", "p_exact": str(p1)}
            if active_bn is not None:
                p2, _ = infer(active_bn, ratings)
                b2 = {"status": "ok", "p_exact": str(p2)}
            else:
                b2 = {"status": "failed", "error": "revision_failed"}
        except Exception as exc:
            b1 = {"status": "failed", "error": str(exc)}
            b2 = {"status": "failed", "error": str(exc)}

    record = {
        "model_id": model_id,
        "tree_id": row["tree_id"],
        "candidate_id": row["candidate_id"],
        "level": row["level"],
        "step": step,
        "split": split,
        "ratings": ratings,
        "arms": {"A1": a1, "A2": a2, "B1": b1, "B2": b2},
    }
    return record, ratings, b2.get("p_exact")


def run_live(prepared_dir: Path, out_dir: Path, vendor_dir: Path, split: str, resume: bool = False) -> None:
    """Run Study 2 across all enabled models and trees (checkpoints after every tree)."""
    models_cfg = read_json(ROOT / "config/models.json")
    cfg = read_json(ROOT / "config/study2.json")
    enabled_models = [m["model_id"] for m in models_cfg["models"] if m.get("enabled")]
    if not enabled_models:
        raise SystemExit("No models enabled in config/models.json (enable models and network_enabled=true to run live).")

    client = OpenRouterClient(models_cfg, root=ROOT)
    candidates = read_jsonl(prepared_dir / f"{split}.inputs.jsonl")
    roots = read_json(prepared_dir / f"{split}.roots.json")["trees"]
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"

    # Load previous checkpoint when resuming
    predictions: list[dict[str, Any]] = read_jsonl(preds_path) if (resume and preds_path.is_file()) else []
    done_trees = {(r["model_id"], r["tree_id"]) for r in predictions if r.get("level") == 2}

    by_tree: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_tree[row["tree_id"]].append(row)

    max_attempts = models_cfg["retries"]["authorship_attempts"]

    for idx, model_id in enumerate(enabled_models):
        for tree_id, rows in sorted(by_tree.items()):
            if resume and (model_id, tree_id) in done_trees:
                continue

            l1_rows = sorted([r for r in rows if r["level"] == 1], key=lambda r: r["candidate_id"])
            l2_rows = sorted([r for r in rows if r["level"] == 2], key=lambda r: r["candidate_id"])

            # Step 1: Synthesize initial program M_0 from the tree's sanitized root train.py
            m0_payload = {
                "instruction": cfg["prompts"]["synthesize_m0"],
                "json_contract": cfg["prompts"]["json_contract"],
                "root_context": roots[tree_id],
            }
            m0, m0_text = synthesize_or_revise(client, model_id, cfg, m0_payload, max_attempts)
            if m0_text is not None:
                write_json(out_dir / f"model-{idx:02d}-{tree_id}-m0.freeze.json", {"model_id": model_id, "text": m0_text})

            active_bn, active_text = m0, m0_text
            history: list[dict[str, Any]] = []

            # Step 2: Sequentially predict each Level-1 proposal, observe its outcome, and revise M_t
            for step, row in enumerate(l1_rows, start=1):
                rec, ratings, p_b2 = predict_candidate(client, model_id, cfg, row, history, m0, active_bn, step, split)
                predictions.append(rec)

                outcome = load_level1_outcome(prepared_dir, vendor_dir, row["candidate_id"])
                history.append({
                    "step": step,
                    "candidate_id": row["candidate_id"],
                    "proposal": row["payload"]["proposal"],
                    "extracted_ratings": ratings,
                    "predicted_p_improve": p_b2,
                    "outcome": outcome,
                })

                if active_bn is not None and active_text is not None:
                    rev_payload = {
                        "instruction": cfg["prompts"]["revise_model"],
                        "previous_model": json.loads(active_text),
                        "observed_level1_history": history,
                    }
                    new_bn, new_text = synthesize_or_revise(client, model_id, cfg, rev_payload, max_attempts, base_bn=m0)
                    if new_bn is not None and new_text is not None:
                        active_bn, active_text = new_bn, new_text
                        write_json(out_dir / f"model-{idx:02d}-{tree_id}-m{step}.freeze.json", {"model_id": model_id, "text": new_text})

            # Step 3: Score all unseen Level-2 proposals under frozen M_4 and full Level-1 history
            for row in l2_rows:
                rec, _, _ = predict_candidate(client, model_id, cfg, row, history, m0, active_bn, len(l1_rows), split)
                predictions.append(rec)

            # Save checkpoint after each completed tree
            write_jsonl(preds_path, predictions)

    print(json.dumps({"stage": "study2", "predictions": len(predictions), "calls": client.calls, "cost_usd": str(client.total_cost)}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 2 (Leaf Sequential MSA) CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare blind Leaf inputs from vendor/EV-estimation")
    p_prep.add_argument("--vendor", default="vendor/EV-estimation")
    p_prep.add_argument("--out", default="runs/leaf-prepared-v1")

    p_run = sub.add_parser("run", help="Run live Study 2 sequential MSA evaluation")
    p_run.add_argument("--prepared", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--vendor", default="vendor/EV-estimation")
    p_run.add_argument("--split", choices=["development", "holdout"], default="holdout")
    p_run.add_argument("--resume", action="store_true")

    p_rev = sub.add_parser("reveal", help="Export holdout outcomes after all 24 candidates are predicted")
    p_rev.add_argument("--prepared", required=True)
    p_rev.add_argument("--run", required=True)
    p_rev.add_argument("--vendor", default="vendor/EV-estimation")

    p_score = sub.add_parser("score", help="Score a completed Study 2 run directory")
    p_score.add_argument("--run", default="results/study2_leaf")
    p_score.add_argument("--outcomes", default=None)

    args = parser.parse_args()
    if args.cmd == "prepare":
        print(json.dumps(prepare_task("leaf", ROOT / args.vendor, ROOT / args.out), indent=2))
    elif args.cmd == "run":
        run_live(ROOT / args.prepared, ROOT / args.out, ROOT / args.vendor, args.split, resume=args.resume)
    elif args.cmd == "reveal":
        run_dir = ROOT / args.run
        print(json.dumps(export_holdout_outcomes(ROOT / args.prepared, run_dir, ROOT / args.vendor, run_dir / "holdout-outcomes.json"), indent=2))
    elif args.cmd == "score":
        outcomes_path = (ROOT / args.outcomes) if args.outcomes else None
        print_study2_table(score_study2(ROOT / args.run, outcomes_path))


if __name__ == "__main__":
    main()
