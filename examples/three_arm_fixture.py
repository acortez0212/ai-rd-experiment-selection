"""Fictional three-arm proof of concept. No API client or real-data loader."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# Only our trusted project source is imported, never a model-selected module.
sys.path.insert(0, str(ROOT / "src"))
from finite_bn import fixed_baseline_spec, freeze_program, infer, verify_frozen

FIXTURE = ROOT / "tests/fixtures/three_arm"
ARTIFACTS = ("program_B.json", "program_C.json", "freeze.json", "predictions.json", "trace.json")
SOURCE_PATHS = (
    "tests/fixtures/blind/candidates.jsonl", "tests/fixtures/three_arm/authored_program.json",
    "tests/fixtures/three_arm/authorship.json", "tests/fixtures/three_arm/direct_forecast.json",
    "tests/fixtures/three_arm/saved_ratings.json", "config/fixture_bayes.json",
    "config/models.json", "config/three_arm_protocol.json", "config/rating_rubric_v1.json",
    "src/finite_bn.py", "examples/three_arm_fixture.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def inputs():
    # Neither expected_answers.json nor an evaluation answer key is read here.
    candidate_lines = (ROOT / SOURCE_PATHS[0]).read_text().splitlines()
    require(len(candidate_lines) == 1, "exactly one fictional candidate required")
    candidate = json.loads(candidate_lines[0])
    require(set(candidate) == {"candidate_id", "task", "task_description", "immediate_parent_context", "idea"}, "unexpected blind input keys")
    require(candidate["task"] == "spooky", "wrong task")
    author = read_json(FIXTURE / "authorship.json")
    direct = read_json(FIXTURE / "direct_forecast.json")
    ratings = read_json(FIXTURE / "saved_ratings.json")
    identity_keys = ("model_id", "model_version", "provider")
    identity = {key: author[key] for key in identity_keys}
    require(identity["model_id"] == "fixture/simulated-model", "this demo accepts fictional responses only")
    for response in (author, direct, ratings):
        require(response.get("fixture_only") is True, "only fictional fixtures are permitted")
        require({key: response[key] for key in identity_keys} == identity, "response model/version/provider mismatch")
    require(candidate["candidate_id"] == direct["candidate_id"] == ratings["candidate_id"], "candidate IDs do not match")
    require(type(direct["probability"]) in (int, float) and 0 <= direct["probability"] <= 1, "invalid direct forecast")
    require(set(ratings["ratings"]) == {"plausibility", "execution_risk"}, "unexpected rating fields")
    require(all(v in ("low", "medium", "high") for v in ratings["ratings"].values()), "invalid rating enum")
    config = read_json(ROOT / "config/models.json")
    protocol = read_json(ROOT / "config/three_arm_protocol.json")
    require(config["network_execution_enabled"] is False and config["request_limit"] == 0 and config["paid_calls_authorized"] is False, "keep existing execution disabled")
    require(protocol["network_execution_enabled"] is False and protocol["request_limit"] == 0 and protocol["paid_calls_authorized"] is False, "protocol must remain offline")
    require(protocol["real_model_ids"] == [m["model_id"] for m in config["models"]], "requested model lineup changed")
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_PATHS}
    common = {
        "rubric_sha256": hashes["config/rating_rubric_v1.json"],
        "protocol_sha256": hashes["config/three_arm_protocol.json"],
        "evaluator_sha256": hashes["src/finite_bn.py"], "fixture_only": True,
    }
    bindings_b = {**common, **identity, "authorship_attempt": author["authorship_attempt"],
                  "source_sha256": hashes["tests/fixtures/three_arm/authored_program.json"]}
    bindings_c = {**common, "model_id": "shared-fixed-baseline", "model_version": "initial-fixture-bayes-v1",
                  "provider": "trusted-local", "authorship_attempt": 1,
                  "source_sha256": hashes["config/fixture_bayes.json"]}
    return candidate, direct, ratings, protocol, hashes, bindings_b, bindings_c


def predict(run_dir):
    candidate, direct, ratings, protocol, hashes, bindings_b, bindings_c = inputs()
    text_b = (FIXTURE / "authored_program.json").read_text()
    text_c = fixed_baseline_spec((ROOT / "config/fixture_bayes.json").read_text())
    # A first valid reusable program must cover every permitted rating pair.
    # No fallback or parameter repair is performed by this trusted interpreter.
    receipts = {"B": freeze_program(text_b, bindings_b), "C": freeze_program(text_c, bindings_c)}
    network_b = verify_frozen(text_b, receipts["B"], bindings_b)
    network_c = verify_frozen(text_c, receipts["C"], bindings_c)
    evidence = ratings["ratings"]
    result_b = infer(network_b, evidence, include_assignments=True)
    result_c = infer(network_c, evidence, include_assignments=True)
    probabilities = {"A": direct["probability"], "B": result_b["probability"], "C": result_c["probability"]}
    exact = {"A": str(Fraction(str(direct["probability"]))), "B": result_b["probability_exact"], "C": result_c["probability_exact"]}
    predictions = {
        "fixture_only": True, "candidate_id": candidate["candidate_id"],
        "model": {key: direct[key] for key in ("model_id", "model_version", "provider")},
        "probabilities": probabilities, "probabilities_exact": exact,
        "spec_sha256": {arm: receipts[arm]["spec_sha256"] for arm in ("B", "C")},
        "rubric_sha256": bindings_b["rubric_sha256"],
        "interpretation": "Handwritten fictional responses, not real model results",
    }
    blind_payload = {key: candidate[key] for key in ("task", "task_description", "immediate_parent_context", "idea")}
    trace = {
        "fixture_only": True, "model_calls_made": 0, "outcomes_read": False,
        "A_fresh_call_payload": blind_payload,
        "rating_fresh_call_payload": {"blind_input": blind_payload, "rubric": read_json(ROOT / "config/rating_rubric_v1.json")},
        "program_authorship_input": {
            "scope": "one reusable spooky program before holdout; no candidate-specific program",
            "task": "spooky", "task_parent_method_context_from_development": candidate["immediate_parent_context"],
            "rubric": read_json(ROOT / "config/rating_rubric_v1.json"), "language": protocol["language"],
        },
        "saved_ratings": evidence, "B_conditioning_input": dict(evidence), "C_conditioning_input": dict(evidence),
        "B_inference": result_b, "C_inference": result_c,
        "contrast": protocol["interpretation"],
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    for filename, text in (("program_B.json", text_b), ("program_C.json", text_c)):
        with (run_dir / filename).open("x") as stream:
            stream.write(text)
    write_json(run_dir / "freeze.json", receipts)
    write_json(run_dir / "predictions.json", predictions)
    write_json(run_dir / "trace.json", trace)
    write_json(run_dir / "run_manifest.json", {
        "fixture_only": True, "source_sha256": hashes,
        "artifact_sha256": {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest() for name in ARTIFACTS},
        "model": predictions["model"], "status": "predictions_frozen_before_outcome_join",
    })
    print(f"Saved fictional predictions to {run_dir}")
    print(json.dumps({"probabilities": probabilities, "exact": exact, "evidence_pairs_validated_per_program": 9}, indent=2))
    print("No outcomes read. Run the separate score command to reveal the fictional result.")


def score(run_dir):
    require(not (run_dir / "scores.json").exists(), "scores already exist; refusing to overwrite")
    _, direct, ratings, _, hashes, bindings_b, bindings_c = inputs()
    manifest = read_json(run_dir / "run_manifest.json")
    require(manifest["source_sha256"] == hashes, "a frozen source/model/rubric/protocol/evaluator changed")
    require(set(manifest["artifact_sha256"]) == set(ARTIFACTS), "unexpected artifact names")
    for name in ARTIFACTS:
        require(hashlib.sha256((run_dir / name).read_bytes()).hexdigest() == manifest["artifact_sha256"][name], "frozen artifact checksum mismatch")
    receipts = read_json(run_dir / "freeze.json")
    networks = {
        "B": verify_frozen((run_dir / "program_B.json").read_text(), receipts["B"], bindings_b),
        "C": verify_frozen((run_dir / "program_C.json").read_text(), receipts["C"], bindings_c),
    }
    prediction = read_json(run_dir / "predictions.json")
    require(prediction["fixture_only"] is True and prediction["model"] == manifest["model"], "fixture/model mismatch")
    expected_identity = {k: bindings_b[k] for k in ("model_id", "model_version", "provider")}
    require(prediction["model"] == expected_identity, "prediction model/version mismatch")
    require(prediction["probabilities"]["A"] == direct["probability"], "direct forecast changed")
    exact = {"A": Fraction(str(direct["probability"]))}
    for arm, network in networks.items():
        checked = infer(network, ratings["ratings"])
        require(prediction["probabilities"][arm] == checked["probability"], "saved inference does not match frozen program")
        require(prediction["spec_sha256"][arm] == network.spec_sha256, "wrong prediction spec checksum")
        exact[arm] = Fraction(checked["probability_exact"])
    require(prediction["probabilities_exact"] == {arm: str(p) for arm, p in exact.items()}, "saved exact probabilities changed")
    # First and only outcome read: evaluation joins the already-saved prediction
    # with a fictional answer key, strictly by opaque candidate ID.
    outcomes = [json.loads(line) for line in (ROOT / "tests/fixtures/evaluation/outcomes.jsonl").read_text().splitlines() if line.strip()]
    indexed = {row["candidate_id"]: row for row in outcomes}
    require(len(indexed) == len(outcomes) == 1 and set(indexed) == {prediction["candidate_id"]}, "answer key must join one-to-one by ID")
    outcome = indexed[prediction["candidate_id"]]
    require(outcome["fixture_only"] is True, "only fictional outcomes are supported")
    gain = Fraction(str(outcome["parent_log_loss"])) - Fraction(str(outcome["candidate_log_loss"]))
    label = int(gain > 0)
    errors = {arm: (p - label) ** 2 for arm, p in exact.items()}
    scores = {
        "fixture_only": True, "candidate_id": prediction["candidate_id"], "candidate_count": 1,
        "gain_exact": str(gain), "improved": label,
        "brier": {arm: float(v) for arm, v in errors.items()},
        "brier_exact": {arm: str(v) for arm, v in errors.items()},
        "interpretation": "One invented arithmetic example; no scientific performance claim",
    }
    write_json(run_dir / "scores.json", scores)
    print(json.dumps(scores, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("predict", "score"))
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = (ROOT / args.run_dir).resolve()
    require(run_dir.is_relative_to(ROOT / "runs") and run_dir != ROOT / "runs", "run directory must be inside this project's runs/")
    (predict if args.command == "predict" else score)(run_dir)


if __name__ == "__main__":
    main()
