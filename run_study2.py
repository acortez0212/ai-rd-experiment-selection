#!/usr/bin/env python3
"""Study 2 (Leaf): Sequential Model Synthesis Architecture (2x2: A1/A2 vs. B1/B2).

Each model reads root/train.py, synthesizes its own 2-4 domain variables and
Bayesian network M_0, observes four Level-1 outcomes sequentially while revising
M_0 -> M_4, and forecasts unseen Level-2 proposals.

Commands:
  python3 run_study2.py prepare --out runs/leaf-prepared-v1
  python3 run_study2.py run --prepared runs/leaf-prepared-v1 --out runs/leaf-live --split holdout [--resume]
  python3 run_study2.py reveal --prepared runs/leaf-prepared-v1 --run runs/leaf-live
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
from src.eval import format_study2_table, score_study2
from src.llm import LLMError, OpenRouterClient


def _parse_direct(raw: str) -> Fraction:
    obj = json.loads(raw)
    if set(obj.keys()) != {"probability"}:
        raise ValueError("expected only {'probability'}")
    p = Fraction(str(obj["probability"]))
    if not (0 <= p <= 1):
        raise ValueError("probability out of [0, 1]")
    return p


def _parse_msa_ratings(raw: str, bn: BayesianNetwork) -> dict[str, str]:
    obj = json.loads(raw)
    expected = {v["name"]: set(v["states"]) for v in bn.observed_schema}
    if set(obj.keys()) != set(expected.keys()):
        raise ValueError("rating keys do not match observed_schema")
    for k, allowed in expected.items():
        if obj[k] not in allowed:
            raise ValueError(f"invalid state {obj[k]!r} for {k}")
    return obj


def _synthesize_or_revise(
    client: OpenRouterClient,
    model_id: str,
    cfg: dict[str, Any],
    payload: dict[str, Any],
    max_attempts: int,
    prev_bn: BayesianNetwork | None = None,
) -> tuple[BayesianNetwork | None, str | None]:
    """Synthesize M_0 or revise M_{t-1} -> M_t with at most 1 validator-only repair."""
    cur_payload = payload
    for _ in range(max_attempts):
        try:
            text, _ = client.call(model_id, cfg["system_prompt"], cur_payload)
            bn = parse_bn(text, expected_task="leaf", schema_version=2)
            if prev_bn is not None:
                check_same_schema(prev_bn, bn)
            return bn, text
        except (BNError, LLMError) as exc:
            cur_payload = {
                "instruction": cfg["prompts"]["repair_model"],
                "validation_error": str(exc),
                "json_contract": cfg["prompts"]["json_contract"],
            }
    return None, None


def run_live(prepared_dir: Path, out_dir: Path, vendor_dir: Path, split: str, resume: bool = False) -> None:
    models_cfg = read_json(ROOT / "config/models.json")
    s2_cfg = read_json(ROOT / "config/study2.json")
    enabled = [m["model_id"] for m in models_cfg["models"] if m.get("enabled")]
    if not enabled:
        raise SystemExit("No models enabled in config/models.json (enable models and network_enabled=true to run live).")

    client = OpenRouterClient(models_cfg, root=ROOT)
    candidates = read_jsonl(prepared_dir / f"{split}.inputs.jsonl")
    roots = read_json(prepared_dir / f"{split}.roots.json")["trees"]
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"

    predictions: list[dict[str, Any]] = read_jsonl(preds_path) if (resume and preds_path.is_file()) else []
    done_trees = {(r["model_id"], r["tree_id"]) for r in predictions if r.get("level") == 2}

    by_tree: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_tree[row["tree_id"]].append(row)

    max_attempts = models_cfg["retries"]["authorship_attempts"]

    for idx, model_id in enumerate(enabled):
        for tree_id, rows in sorted(by_tree.items()):
            if resume and (model_id, tree_id) in done_trees:
                continue
            l1_rows = sorted([r for r in rows if r["level"] == 1], key=lambda r: r["candidate_id"])
            l2_rows = sorted([r for r in rows if r["level"] == 2], key=lambda r: r["candidate_id"])

            # Step 0: Synthesize initial program M_0 from root/train.py
            m0_payload = {
                "instruction": s2_cfg["prompts"]["synthesize_m0"],
                "json_contract": s2_cfg["prompts"]["json_contract"],
                "root_context": roots[tree_id],
            }
            m0, m0_text = _synthesize_or_revise(client, model_id, s2_cfg, m0_payload, max_attempts)
            if m0_text is not None:
                write_json(out_dir / f"model-{idx:02d}-{tree_id}-m0.freeze.json", {"model_id": model_id, "text": m0_text})

            active_bn, active_text = m0, m0_text
            history: list[dict[str, Any]] = []

            # Helper to predict one candidate across A1, A2, B1, B2
            def predict_one(row: dict[str, Any], step: int) -> tuple[dict[str, Any], dict[str, str] | None, str | None]:
                # A1: zero-shot direct
                try:
                    raw_a1, _ = client.call(model_id, s2_cfg["system_prompt"], {"instruction": s2_cfg["prompts"]["direct_zero_shot"], "candidate": row["payload"]})
                    a1 = {"status": "ok", "p_exact": str(_parse_direct(raw_a1))}
                except Exception as exc:
                    a1 = {"status": "failed", "error": str(exc)}

                # A2: direct + causal observed Level-1 history (copies A1 when history is empty)
                if not history:
                    a2 = dict(a1)
                else:
                    try:
                        raw_a2, _ = client.call(model_id, s2_cfg["system_prompt"], {"instruction": s2_cfg["prompts"]["direct_with_history"], "observed_level1_history": history, "candidate": row["payload"]})
                        a2 = {"status": "ok", "p_exact": str(_parse_direct(raw_a2))}
                    except Exception as exc:
                        a2 = {"status": "failed", "error": str(exc)}

                # B1 (static M_0) and B2 (current revised M_t) on identical extracted ratings
                ratings = None
                if m0 is None:
                    b1 = {"status": "failed", "error": "m0_failed"}
                    b2 = {"status": "failed", "error": "m0_failed"}
                else:
                    try:
                        raw_r, _ = client.call(model_id, s2_cfg["system_prompt"], {"instruction": s2_cfg["prompts"]["extract_ratings"], "observed_schema": m0.observed_schema, "candidate": row["payload"]})
                        ratings = _parse_msa_ratings(raw_r, m0)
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

                rec = {
                    "model_id": model_id,
                    "tree_id": tree_id,
                    "candidate_id": row["candidate_id"],
                    "level": row["level"],
                    "step": step,
                    "split": split,
                    "ratings": ratings,
                    "arms": {"A1": a1, "A2": a2, "B1": b1, "B2": b2},
                }
                return rec, ratings, b2.get("p_exact")

            # Steps 1..4: Predict Level-1, observe real outcome, revise M_{t-1} -> M_t
            for step, row in enumerate(l1_rows, start=1):
                rec, ratings, p_b2 = predict_one(row, step)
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
                if active_bn is not None:
                    rev_payload = {
                        "instruction": s2_cfg["prompts"]["revise_model"],
                        "previous_model": json.loads(active_text),
                        "observed_level1_history": history,
                    }
                    new_bn, new_text = _synthesize_or_revise(client, model_id, s2_cfg, rev_payload, max_attempts, prev_bn=m0)
                    if new_bn is not None and new_text is not None:
                        active_bn, active_text = new_bn, new_text
                        write_json(out_dir / f"model-{idx:02d}-{tree_id}-m{step}.freeze.json", {"model_id": model_id, "text": new_text})

            # Step 5: Forecast all unseen Level-2 candidates under frozen M_4 & full L1 history
            for row in l2_rows:
                rec, _, _ = predict_one(row, step=len(l1_rows))
                predictions.append(rec)

            # Checkpoint after every completed tree
            write_jsonl(preds_path, predictions)

    print(json.dumps({"stage": "study2-live", "predictions": len(predictions), "calls": client.calls, "cost_usd": str(client.total_cost)}))


def main() -> None:
    p = argparse.ArgumentParser(description="Study 2 (Leaf Sequential MSA) CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="Prepare blind Leaf inputs from vendor/EV-estimation")
    sp.add_argument("--vendor", default="vendor/EV-estimation")
    sp.add_argument("--out", default="runs/leaf-prepared-v1")

    sr = sub.add_parser("run", help="Run live Study 2 sequential MSA evaluation")
    sr.add_argument("--prepared", required=True)
    sr.add_argument("--out", required=True)
    sr.add_argument("--vendor", default="vendor/EV-estimation")
    sr.add_argument("--split", choices=["development", "holdout"], default="holdout")
    sr.add_argument("--resume", action="store_true")

    sv = sub.add_parser("reveal", help="Export holdout outcomes after complete prediction grid")
    sv.add_argument("--prepared", required=True)
    sv.add_argument("--run", required=True)
    sv.add_argument("--vendor", default="vendor/EV-estimation")

    ss = sub.add_parser("score", help="Score a completed Study 2 run directory")
    ss.add_argument("--run", default="results/study2_leaf")
    ss.add_argument("--outcomes", default=None)

    args = p.parse_args()
    if args.cmd == "prepare":
        print(json.dumps(prepare_task("leaf", ROOT / args.vendor, ROOT / args.out), indent=2))
    elif args.cmd == "run":
        run_live(ROOT / args.prepared, ROOT / args.out, ROOT / args.vendor, args.split, resume=args.resume)
    elif args.cmd == "reveal":
        run_dir = ROOT / args.run
        print(json.dumps(export_holdout_outcomes(ROOT / args.prepared, run_dir, ROOT / args.vendor, run_dir / "holdout-outcomes.json"), indent=2))
    elif args.cmd == "score":
        run_dir = ROOT / args.run
        outcomes_path = (ROOT / args.outcomes) if args.outcomes else None
        summary = score_study2(run_dir, outcomes_path)
        print(format_study2_table(summary))


if __name__ == "__main__":
    main()
