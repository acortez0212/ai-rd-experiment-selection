"""A single fictional example. No APIs, upstream imports, or outcome reads."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def single_record(relative_path):
    records = [json.loads(line) for line in (FIXTURES / relative_path).read_text().splitlines() if line.strip()]
    if len(records) != 1:
        raise ValueError("This example supports exactly one fictional record per file")
    return records[0]


def posterior(prior, likelihood_true, likelihood_false):
    return prior * likelihood_true / (prior * likelihood_true + (1 - prior) * likelihood_false)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="A new directory under runs/")
    args = parser.parse_args()
    run_dir = (ROOT / args.run_dir).resolve()
    if not run_dir.is_relative_to(ROOT / "runs") or run_dir == ROOT / "runs":
        raise ValueError("Use a new directory inside this project's runs/ folder")

    # Read only the blind candidate and two explicitly simulated model responses.
    candidate = single_record("blind/candidates.jsonl")
    ratings = single_record("simulated_model/ratings.jsonl")
    llm = single_record("simulated_model/same_model_probabilities.jsonl")
    if set(candidate) != {"candidate_id", "task", "task_description", "immediate_parent_context", "idea"}:
        raise ValueError("Unexpected candidate fields; do not pass complete source rows")
    if not (candidate["candidate_id"] == ratings["candidate_id"] == llm["candidate_id"]):
        raise ValueError("Fixture candidate IDs must match")
    if ratings["model_id"] != llm["model_id"] or ratings["model_id"] != "fixture/simulated-model":
        raise ValueError("Both handwritten responses must identify the same fictional model")
    if ratings["fixture_only"] is not True or llm["fixture_only"] is not True:
        raise ValueError("Only simulated responses are supported")
    saved_ratings = {k: ratings[k] for k in ("plausibility", "execution_risk")}
    if any(v not in {"low", "medium", "high"} for v in saved_ratings.values()):
        raise ValueError("Ratings must be low, medium, or high")
    if type(llm["probability"]) not in (int, float) or not 0 <= llm["probability"] <= 1:
        raise ValueError("A probability must be a finite number in [0, 1]")

    rule = json.loads((ROOT / "config/fixture_bayes.json").read_text())
    plausibility = saved_ratings["plausibility"]
    risk = saved_ratings["execution_risk"]
    sound = posterior(rule["priors"]["sound"], rule["plausibility_likelihood"]["sound"][plausibility], rule["plausibility_likelihood"]["unsound"][plausibility])
    execution_ok = posterior(rule["priors"]["execution_ok"], rule["execution_risk_likelihood"]["execution_ok"][risk], rule["execution_risk_likelihood"]["execution_problem"][risk])
    table = rule["improvement_probability"]
    bayes = (
        sound * execution_ok * table["sound_and_execution_ok"]
        + sound * (1 - execution_ok) * table["sound_and_execution_problem"]
        + (1 - sound) * execution_ok * table["unsound_and_execution_ok"]
        + (1 - sound) * (1 - execution_ok) * table["unsound_and_execution_problem"]
    )
    prediction = {
        "candidate_id": candidate["candidate_id"],
        "model_id": ratings["model_id"],
        "fixture_only": True,
        "same_model_probability": llm["probability"],
        "bayes_probability": bayes,
    }
    # IDs are routing metadata. The model payloads do not contain IDs or trees.
    trace = {
        "fixture_only": True,
        "candidate_id": candidate["candidate_id"],
        "model_id_for_both_calls": ratings["model_id"],
        "rating_call_payload": {k: candidate[k] for k in ("task", "task_description", "immediate_parent_context", "idea")},
        "saved_ratings": saved_ratings,
        "fresh_aggregation_call_payload": dict(saved_ratings),
        "posterior_sound": sound,
        "posterior_execution_ok": execution_ok,
        "probabilities": prediction,
        "model_calls_made": 0,
        "outcomes_read": False,
    }
    # Refuse to overwrite any existing run, including a partially completed one.
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "predictions.jsonl").open("x") as f:
        f.write(json.dumps(prediction, allow_nan=False) + "\n")
    with (run_dir / "prompt_trace.json").open("x") as f:
        f.write(json.dumps(trace, indent=2, allow_nan=False) + "\n")
    print(f"Fictional example saved in {run_dir}")
    print(f"Ratings: {saved_ratings}; same-model P(improve)={llm['probability']:.10f}; Bayesian={bayes:.10f}")
    print("Predictions are saved. Run score_fixture.py separately to reveal the fictional outcome.")


if __name__ == "__main__":
    main()
