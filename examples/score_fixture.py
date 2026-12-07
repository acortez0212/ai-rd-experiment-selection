"""Evaluation only: join saved fictional predictions to the fictional answer key."""

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def indexed_records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    indexed = {row["candidate_id"]: row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError("Expected nonempty records with unique candidate IDs")
    if any(row.get("fixture_only") is not True for row in rows):
        raise ValueError("This evaluator supports fictional fixtures only")
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="A previously saved fixture run under runs/")
    args = parser.parse_args()
    run_dir = (ROOT / args.run_dir).resolve()
    if not run_dir.is_relative_to(ROOT / "runs") or run_dir == ROOT / "runs":
        raise ValueError("Use an existing directory inside this project's runs/ folder")
    if (run_dir / "scores.json").exists():
        raise FileExistsError("Scores already exist; refusing to overwrite them")

    # This is the only example script that opens the answer key, after loading
    # predictions that the separate prediction script has already saved.
    predictions = indexed_records(run_dir / "predictions.jsonl")
    outcomes = indexed_records(ROOT / "tests/fixtures/evaluation/outcomes.jsonl")
    if predictions.keys() != outcomes.keys():
        raise ValueError("Predictions and answer key must have a one-to-one ID match")
    scored = []
    for candidate_id, prediction in predictions.items():
        outcome = outcomes[candidate_id]
        for key in ("same_model_probability", "bayes_probability"):
            value = prediction[key]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid saved probability")
        for key in ("parent_log_loss", "candidate_log_loss"):
            value = outcome[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Invalid fictional score")
        gain = outcome["parent_log_loss"] - outcome["candidate_log_loss"]
        label = int(gain > 0)
        scored.append({
            **prediction,
            "parent_log_loss": outcome["parent_log_loss"],
            "candidate_log_loss": outcome["candidate_log_loss"],
            "gain": gain,
            "improved": label,
            "same_model_brier": (prediction["same_model_probability"] - label) ** 2,
            "bayes_brier": (prediction["bayes_probability"] - label) ** 2,
        })
    summary = {
        "fixture_only": True,
        "candidate_count": len(scored),
        "mean_same_model_brier": sum(r["same_model_brier"] for r in scored) / len(scored),
        "mean_bayes_brier": sum(r["bayes_brier"] for r in scored) / len(scored),
        "rows": scored,
        "interpretation": "Fictional arithmetic demonstration, not an experimental result",
    }
    with (run_dir / "scores.json").open("x") as f:
        f.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
