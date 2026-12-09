"""Study 2 CLI: Sequential Model Synthesis Architecture (MSA) on Leaf Classification."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from msa_data import export_msa_outcomes, prepare_leaf
from msa_report import generate_msa_report
from msa_runner import (MockMsaProvider, run_msa, score_msa_run, synthetic_msa_outcomes)
from openrouter_client import OpenRouterProvider
from spooky_data import read_json, require


def output_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT / "runs") and path != ROOT / "runs", "outputs must be under project runs/")
    return path


def msa_guard(command, prepared=None, *, split="development"):
    """Block subprocesses, offline sockets, and cross-split/unauthorized reads."""
    prepared = Path(prepared).resolve() if prepared else None
    vendor = (ROOT / "vendor").resolve()
    network_allowed = (command == "run-live")

    def audit(event, args):
        if event in {"subprocess.Popen", "os.system"}:
            raise RuntimeError("MSA pipeline blocks subprocess execution")
        if not network_allowed and event.startswith("socket."):
            raise RuntimeError("offline MSA stage blocks network execution")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            mode, flags = args[1], args[2]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            )
            if not writing:
                if command in ("run", "synthetic-outcomes", "score", "report") and path.is_relative_to(vendor):
                    raise RuntimeError("offline MSA stage cannot read vendor data")
                if command in ("run", "run-live") and prepared:
                    other = "holdout" if split == "development" else "development"
                    forbidden = {prepared / f"{other}.inputs.jsonl", prepared / f"{other}.roots.json", prepared / "leakage_report.json"}
                    if command == "run":
                        forbidden.add(prepared / "private_index.json")
                    if path in forbidden or "outcome" in path.name.casefold():
                        raise RuntimeError("MSA prediction cannot read opposite split or outcome files")
    sys.addaudithook(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Prepare blind leaf inputs and per-tree root scripts (zero outcomes decoded)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("run", help="Offline mocked sequential MSA run on leaf-fable development tree")
    p.add_argument("--prepared", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--level2-limit", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run without re-running completed freeze/prediction rows")
    p = sub.add_parser("run-live", help="Authorized live sequential MSA run on leaf (requires config/models.json opt-in)")
    p.add_argument("--prepared", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=("development", "holdout"), required=True)
    p.add_argument("--level2-limit", type=int, default=None, help="Development pilot limit only; forbidden for holdout")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted live run without re-running completed freeze/prediction rows")
    p = sub.add_parser("synthetic-outcomes", help="Create synthetic outcomes for mock MSA evaluator checks")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("export-development-outcomes", help="Export real leaf-fable development outcomes (policy 5B)")
    p.add_argument("--prepared", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("export-holdout-outcomes", help="Strict complete-grid 24-row leaf holdout outcome reveal gate")
    p.add_argument("--prepared", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score", help="Score saved MSA predictions (Level 2 primary + Level 1 sequential)")
    p.add_argument("--run", required=True)
    p.add_argument("--outcomes", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("report", help="Generate Study 2 Markdown report from run directory and scores.json")
    p.add_argument("--run", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)

    args = parser.parse_args()
    prepared = (ROOT / args.prepared).resolve() if hasattr(args, "prepared") and args.prepared else None
    out = output_path(args.out)
    split = getattr(args, "split", "development")
    msa_guard(args.command, prepared, split=split)
    resume = getattr(args, "resume", False)
    if resume:
        require(out.is_dir() and not (out / "run_manifest.json").exists(), "resume requires an incomplete existing run directory")
    else:
        require(not out.exists(), "output already exists; choose a fresh name")

    if args.command == "prepare":
        lock = read_json(ROOT / "docs/upstream.json")
        res = prepare_leaf(ROOT / "vendor/EV-estimation", out, lock["data_sha256"])
        summary = {"stage": "msa-prepare", "task": "leaf", "raw_counts": res["raw_counts"],
                   "eligible_counts": res["eligible_counts"], "depth2_joins": res["depth2_immediate_parent_joins_verified"],
                   "outcome_values_decoded": False}
    elif args.command == "run":
        res = run_msa(ROOT, prepared, out, MockMsaProvider(), mode="mock", split="development", level2_limit=args.level2_limit, resume=resume)
        summary = {"stage": "msa-mock-run", "models": len(res["model_ids"]), "candidates": len(res["candidate_ids"]),
                   "provider_calls": res["provider_calls"], "api_calls": 0, "scientific_results": False}
    elif args.command == "run-live":
        config = read_json(ROOT / "config/models.json")
        prompts = read_json(ROOT / "config/prompts_v1.json")
        provider = OpenRouterProvider(config, prompts)
        res = run_msa(ROOT, prepared, out, provider, mode="live", split=args.split,
                      vendor=ROOT / "vendor/EV-estimation", level2_limit=args.level2_limit, resume=resume)
        summary = {"stage": "msa-live-run", "split": res["split"], "models": len(res["model_ids"]),
                   "candidates": len(res["candidate_ids"]), "api_calls": res["api_calls"],
                   "total_cost_usd": res["usage_summary"]["total_cost_usd"],
                   "holdout_complete_pool": res["holdout_complete_pool"], "level2_outcomes_read": False}
    elif args.command == "synthetic-outcomes":
        n = synthetic_msa_outcomes((ROOT / args.run).resolve(), out)
        summary = {"stage": "msa-synthetic-outcomes", "n": n}
    elif args.command == "export-development-outcomes":
        n = export_msa_outcomes(ROOT / "vendor/EV-estimation", prepared, (ROOT / args.run).resolve() / "run_manifest.json",
                                out, expected_split="development")
        summary = {"stage": "msa-dev-outcomes", "n": n}
    elif args.command == "export-holdout-outcomes":
        n = export_msa_outcomes(ROOT / "vendor/EV-estimation", prepared, (ROOT / args.run).resolve() / "run_manifest.json",
                                out, expected_split="holdout")
        summary = {"stage": "msa-holdout-outcomes", "n": n, "complete_holdout_pool": True}
    elif args.command == "score":
        res = score_msa_run((ROOT / args.run).resolve(), (ROOT / args.outcomes).resolve(), out)
        summary = {"stage": "msa-score", "mode": res["mode"], "split": res["split"],
                   "pool_counts": res["pool_counts"], "scientific_results": res["scientific_results"]}
    else:
        path = generate_msa_report((ROOT / args.run).resolve(), (ROOT / args.scores).resolve(), out)
        summary = {"stage": "msa-report", "report": str(path.relative_to(ROOT))}
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
