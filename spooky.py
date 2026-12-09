"""Offline Spooky pipeline entry point. No network transport is implemented."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from spooky_data import (export_development_outcomes, prepare, read_json, require)
from spooky_runner import MockProvider, run_offline, score_run, synthetic_outcomes


def output_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT / "runs") and path != ROOT / "runs", "outputs must be under project runs/")
    return path


def offline_guard(command, prepared=None, out_dir=None):
    """Fail closed on network/process activity; mock prediction cannot read labels."""
    prepared = Path(prepared).resolve() if prepared else None
    vendor = (ROOT / "vendor").resolve()
    allowed = {(ROOT / name).resolve() for name in (
        "config/models.json", "config/arm_c_baseline_v1.json", "config/fixture_bayes.json", "config/rating_rubric_v1.json", "config/three_arm_protocol.json", "config/offline_protocol.json",
        "src/finite_bn.py", "src/spooky_data.py", "src/spooky_eval.py", "src/spooky_runner.py", "spooky.py", "tests/fixtures/three_arm/authored_program.json")}
    if prepared:
        allowed.update({(prepared / "manifest.json").resolve(), (prepared / "development.inputs.jsonl").resolve()})
    def audit(event, args):
        if event.startswith("socket.") or event in {"subprocess.Popen", "os.system"}:
            raise RuntimeError("offline pipeline blocks network and subprocess execution")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            mode, flags = args[1], args[2]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if not writing:
                if command not in ("prepare", "export-development-outcomes") and path.is_relative_to(vendor):
                    raise RuntimeError("this stage cannot read vendor data")
                if command == "run":
                    if path not in allowed and not (out_dir and path.is_relative_to(out_dir)):
                        raise RuntimeError("mock prediction attempted a read outside its explicit input allowlist")
                    if (prepared and path in {prepared / "holdout.inputs.jsonl", prepared / "private_index.json", prepared / "leakage_report.json"}) or "outcome" in path.name.casefold() or path.name == "expected_answers.json" or "evaluation" in path.parts:
                        raise RuntimeError("mock prediction cannot read holdout, private mappings or outcomes")
    sys.addaudithook(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Prepare blind inputs and whole-tree metadata, without decoding labels")
    p.add_argument("--out", required=True)
    p = commands.add_parser("run", help="Development-only mocked A/rating/authorship calls")
    p.add_argument("--prepared", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--split", choices=("development",), default="development")
    p.add_argument("--response-mode", choices=("mock",), default="mock")
    p = commands.add_parser("synthetic-outcomes", help="Make clearly synthetic outcomes for evaluator checks")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("score", help="Evaluation-only scoring of saved predictions")
    p.add_argument("--run", required=True)
    p.add_argument("--outcomes", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("export-development-outcomes", help="Separate evaluation-only real development labels; never part of the dry run")
    p.add_argument("--prepared", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    prepared = (ROOT / args.prepared).resolve() if hasattr(args, "prepared") else None
    out = output_path(args.out)
    offline_guard(args.command, prepared, out)
    require(not out.exists(), "output already exists; choose a fresh name")
    if args.command == "prepare":
        lock = read_json(ROOT / "docs/upstream.json")
        result = prepare(ROOT / "vendor/EV-estimation", out, lock["data_sha256"])
        summary = {"stage": "prepare", "raw_counts": result["raw_counts"], "eligible_counts": result["eligible_counts"],
                   "depth2_joins": result["depth2_immediate_parent_joins_verified"], "outcome_values_decoded": False}
    elif args.command == "run":
        provider = MockProvider((ROOT / "tests/fixtures/three_arm/authored_program.json").read_text())
        result = run_offline(ROOT, prepared, out, provider, limit=args.limit)
        summary = {"stage": "mock-run", "models": len(result["model_ids"]), "development_candidates": len(result["candidate_ids"]),
                   "provider_calls": result["provider_calls"], "api_calls": 0, "outcomes_read": False, "scientific_results": False}
    elif args.command == "synthetic-outcomes":
        n = synthetic_outcomes((ROOT / args.run).resolve(), out)
        summary = {"stage": "synthetic-outcomes", "n": n, "real_outcomes_read": False}
    elif args.command == "score":
        result = score_run((ROOT / args.run).resolve(), (ROOT / args.outcomes).resolve(), out)
        summary = {"stage": "mock-evaluator-check", "pool_size": result["prediction_pool_size"],
                   "common_all_models_all_arms_n": result["common_all_models_all_arms_n"], "scientific_results": False}
    else:
        n = export_development_outcomes(ROOT / "vendor/EV-estimation", prepared, (ROOT / args.run).resolve() / "run_manifest.json", out)
        summary = {"stage": "evaluation-only-development-export", "n": n, "holdout_outcomes_decoded": False}
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
