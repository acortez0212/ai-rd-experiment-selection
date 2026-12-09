"""Spooky pipeline CLI: offline preparation/mocks plus separately authorized OpenRouter live mode."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from openrouter_client import OpenRouterProvider, check_openrouter_models
from spooky_data import (export_development_outcomes, export_holdout_outcomes, prepare, read_json, require)
from spooky_report import generate_report
from spooky_runner import MockProvider, run_live, run_offline, score_run, synthetic_outcomes


def output_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT / "runs") and path != ROOT / "runs", "outputs must be under project runs/")
    return path


def offline_guard(command, prepared=None, out_dir=None, *, split="development"):
    """Fail closed on unauthorized network, process, or outcome/label file access."""
    prepared = Path(prepared).resolve() if prepared else None
    vendor = (ROOT / "vendor").resolve()
    network_allowed = command in ("run-live", "check-models")
    allowed = {(ROOT / name).resolve() for name in (
        "config/models.json", "config/arm_c_baseline_v1.json", "config/fixture_bayes.json",
        "config/rating_rubric_v1.json", "config/three_arm_protocol.json", "config/offline_protocol.json",
        "config/prompts_v1.json", "src/finite_bn.py", "src/spooky_data.py", "src/spooky_eval.py",
        "src/spooky_runner.py", "src/openrouter_client.py", "src/spooky_report.py",
        "spooky.py", "tests/fixtures/three_arm/authored_program.json")}
    if prepared:
        allowed.update({(prepared / "manifest.json").resolve(), (prepared / "development.inputs.jsonl").resolve()})

    def audit(event, args):
        if event in {"subprocess.Popen", "os.system"}:
            raise RuntimeError("pipeline blocks subprocess execution")
        if not network_allowed and event.startswith("socket."):
            raise RuntimeError("offline pipeline blocks network and subprocess execution")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            mode, flags = args[1], args[2]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            )
            if not writing:
                if command not in ("prepare", "export-development-outcomes", "export-holdout-outcomes") and path.is_relative_to(vendor):
                    raise RuntimeError("this stage cannot read vendor data")
                if command == "run":
                    if path not in allowed and not (out_dir and path.is_relative_to(out_dir)):
                        raise RuntimeError("mock prediction attempted a read outside its explicit input allowlist")
                    if (prepared and path in {prepared / "holdout.inputs.jsonl", prepared / "private_index.json", prepared / "leakage_report.json"}) or "outcome" in path.name.casefold() or path.name == "expected_answers.json" or "evaluation" in path.parts:
                        raise RuntimeError("mock prediction cannot read holdout, private mappings or outcomes")
                if command == "run-live":
                    other_split = "holdout.inputs.jsonl" if split == "development" else "development.inputs.jsonl"
                    forbidden = {prepared / other_split, prepared / "private_index.json", prepared / "leakage_report.json"} if prepared else set()
                    if path in forbidden or "outcome" in path.name.casefold() or path.name == "expected_answers.json" or "evaluation" in path.parts:
                        raise RuntimeError("live prediction cannot read private mappings, other split, or outcomes")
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
    p = commands.add_parser("check-models", help="Read-only $0 OpenRouter catalog/pricing check for configured models")
    p.add_argument("--out", required=False)
    p = commands.add_parser("run-live", help="Separately authorized OpenRouter live run (requires config/models.json opt-in + OPENROUTER_API_KEY)")
    p.add_argument("--prepared", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=("development", "holdout"), required=True)
    p.add_argument("--limit", type=int, default=None, help="Development pilot limit only; forbidden for holdout")
    p = commands.add_parser("synthetic-outcomes", help="Make clearly synthetic outcomes for evaluator checks")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("score", help="Evaluation-only scoring of saved predictions")
    p.add_argument("--run", required=True)
    p.add_argument("--outcomes", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("export-development-outcomes", help="Separate evaluation-only real development labels (policy 5B)")
    p.add_argument("--prepared", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("export-holdout-outcomes", help="Strict complete-grid 24-row holdout reveal gate (requires verified live holdout run)")
    p.add_argument("--prepared", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("report", help="Generate Markdown summary report from a run directory and scores.json")
    p.add_argument("--run", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)

    args = parser.parse_args()
    prepared = (ROOT / args.prepared).resolve() if hasattr(args, "prepared") and args.prepared else None
    out = output_path(args.out) if hasattr(args, "out") and args.out else None
    split = getattr(args, "split", "development")
    offline_guard(args.command, prepared, out, split=split)
    if out is not None:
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
    elif args.command == "check-models":
        config = read_json(ROOT / "config/models.json")
        summary = check_openrouter_models(config)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("x") as stream:
                stream.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    elif args.command == "run-live":
        config = read_json(ROOT / "config/models.json")
        prompts = read_json(ROOT / "config/prompts_v1.json")
        provider = OpenRouterProvider(config, prompts)
        result = run_live(ROOT, prepared, out, provider, split=args.split, limit=args.limit)
        summary = {"stage": "live-run", "split": result["split"], "models": len(result["model_ids"]),
                   "candidates": len(result["candidate_ids"]), "api_calls": result["api_calls"],
                   "total_cost_usd": result["usage_summary"]["total_cost_usd"],
                   "holdout_complete_pool": result["holdout_complete_pool"], "outcomes_read": False}
    elif args.command == "synthetic-outcomes":
        n = synthetic_outcomes((ROOT / args.run).resolve(), out)
        summary = {"stage": "synthetic-outcomes", "n": n, "real_outcomes_read": False}
    elif args.command == "score":
        result = score_run((ROOT / args.run).resolve(), (ROOT / args.outcomes).resolve(), out)
        summary = {"stage": "score", "mode": result["mode"], "split": result["split"],
                   "pool_size": result["prediction_pool_size"],
                   "common_all_models_all_arms_n": result["common_all_models_all_arms_n"],
                   "scientific_results": result["scientific_results"]}
    elif args.command == "export-development-outcomes":
        n = export_development_outcomes(ROOT / "vendor/EV-estimation", prepared, (ROOT / args.run).resolve() / "run_manifest.json", out)
        summary = {"stage": "evaluation-only-development-export", "n": n, "holdout_outcomes_decoded": False}
    elif args.command == "export-holdout-outcomes":
        n = export_holdout_outcomes(ROOT / "vendor/EV-estimation", prepared, (ROOT / args.run).resolve() / "run_manifest.json", out)
        summary = {"stage": "evaluation-only-holdout-export", "n": n, "complete_holdout_pool": True}
    else:
        report_path = generate_report((ROOT / args.run).resolve(), (ROOT / args.scores).resolve(), out)
        summary = {"stage": "report", "report": str(report_path.relative_to(ROOT))}
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
