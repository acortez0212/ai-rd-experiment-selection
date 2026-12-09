"""Offline data-boundary, parent, orchestration, failure and metric tests."""
from collections import Counter
import copy
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spooky_data import (DataError, TREES, checksum, export_development_outcomes,
    load_prepared, prepare, project_object, read_json, read_jsonl, validate_blind, write_json)
from spooky_eval import score, tie_averaged_top_k
from spooky_runner import (MockProvider, parse_direct, parse_ratings, run_offline,
                           score_run, synthetic_outcomes, verify_run)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.vendor = self.work / "vendor"
        (self.vendor / "data").mkdir(parents=True)
        self.rows = []
        for ti, tree in enumerate(TREES):
            for depth in (1, 2):
                node = f"{ti*16+depth:08x}"
                parent = "root" if depth == 1 else f"{ti*16+1:08x}"
                row = {"id": f"{tree}/{parent}->{node}", "tree": tree, "task_short": "spooky", "node": node,
                       "parent_node": parent, "level": depth, "metric": "3-class log loss", "lower_is_better": True,
                       "writer": f"Writer {ti}", "title": f"Variant {ti*2+depth}", "idea": f"Add feature family {ti*2+depth}.",
                       "parent_score": 0.7, "new_score": 0.5 if depth == 1 else 0.6,
                       "prompted_direction": "improve", "change_sigma": 99, "in_main_results": False}
                if tree != "spooky-fable":
                    row.update(parent_score="HELDOUT_SECRET", new_score="HELDOUT_SECRET", prompted_direction="HELDOUT_SECRET")
                self.rows.append(row)
                folder = self.vendor / "data/code" / tree / parent
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "train.py").write_text(f"# PARENT_{'ROOT' if depth==1 else 'CHILD'}\n# {tree} Writer {ti}\nraise RuntimeError('VENDOR MUST NEVER EXECUTE')\n")
        self.prepared = self.work / "prepared"
        self.run = self.work / "run"
        self.spec = (ROOT / "tests/fixtures/three_arm/authored_program.json").read_text()
        self.save_source()

    def save_source(self):
        path = self.vendor / "data/ideas.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        self.source_hash = checksum(path)

    def prepare(self):
        return prepare(self.vendor, self.prepared, self.source_hash, salt="test-salt")

    def run_mock(self, provider=None):
        self.prepare()
        return run_offline(ROOT, self.prepared, self.run, provider or MockProvider(self.spec), limit=2)

    def test_projection_skips_nested_values_and_escaped_delimiters(self):
        text = '{"task_short":"spooky","hidden":{"s":"x,}\\\"","list":[1,{"a":2}]},"level":2}'
        self.assertEqual(project_object(text, {"task_short", "level"}), {"task_short": "spooky", "level": 2})
        for bad in ('{"x":1,"x":2}', '{"x":1,}', '{"x":[1,2}', '[]'):
            with self.assertRaises((ValueError, DataError)):
                project_object(bad, {"x"})

    def test_no_outcome_values_deserialized_and_whole_tree_split(self):
        original_decode = json.JSONDecoder.decode
        def protected_decode(decoder, text, *args, **kwargs):
            if "HELDOUT_SECRET" in text:
                raise AssertionError("holdout value was deserialized")
            return original_decode(decoder, text, *args, **kwargs)
        with patch.object(json.JSONDecoder, "decode", protected_decode):
            manifest = self.prepare()
        self.assertFalse(manifest["outcome_values_decoded"])
        self.assertEqual(manifest["depth2_immediate_parent_joins_verified"], 3)
        self.assertEqual(manifest["raw_counts"], {"development": 2, "holdout": 4})
        index = read_json(self.prepared / "private_index.json")["records"]
        self.assertTrue(all((r["tree"] == "spooky-fable") == (r["split"] == "development") for r in index))
        for name in ("development.inputs.jsonl", "holdout.inputs.jsonl", "leakage_report.json", "manifest.json", "private_index.json"):
            self.assertNotIn("HELDOUT_SECRET", (self.prepared / name).read_text())

    def test_depth2_uses_immediate_parent_not_root(self):
        self.prepare()
        index = read_json(self.prepared / "private_index.json")["records"]
        child = next(r for r in index if r["split"] == "development" and r["level"] == 2)
        records = read_jsonl(self.prepared / "development.inputs.jsonl")
        payload = next(r["payload"] for r in records if r["candidate_id"] == child["candidate_id"])
        self.assertIn("PARENT_CHILD", payload["parent_context"]["text"])
        self.assertNotIn("PARENT_ROOT", payload["parent_context"]["text"])

    def test_identity_redaction_and_strict_allowlist(self):
        self.prepare()
        for record in read_jsonl(self.prepared / "development.inputs.jsonl"):
            text = json.dumps(record)
            self.assertNotIn("spooky-fable", text)
            self.assertNotIn("Writer 0", text)
            self.assertNotIn("parent_score", text)
            self.assertNotIn("prompted_direction", text)
            self.assertNotIn("00000001", text)
            altered = copy.deepcopy(record)
            altered["payload"]["new_score"] = 0.2
            with self.assertRaises(DataError):
                validate_blind(altered)

    def test_possible_outcome_text_quarantined_without_echoing_values(self):
        self.rows[0]["idea"] = "Measured log loss: 0.123456789"
        self.save_source()
        manifest = self.prepare()
        self.assertEqual(manifest["eligible_counts"]["development"], 1)
        report = (self.prepared / "leakage_report.json").read_text()
        self.assertNotIn("0.123456789", report)
        self.assertIn("possible_measured_result_in_text", report)

    def test_score_numbers_in_parent_source_are_masked_not_quarantined(self):
        root = self.vendor / "data/code/spooky-fable/root/train.py"
        root.write_text(
            '"""Targets the historical leaderboard median (~0.42 log loss, ~.41 log loss, 4.2e-1 log loss, ~1.2E-01 log loss).\n'
            'Uses 3-class log loss; C=0.42."""\n' + root.read_text()
        )
        manifest = self.prepare()
        self.assertEqual(manifest["eligible_counts"]["development"], 2)
        texts = [r["payload"]["parent_context"]["text"] for r in read_jsonl(self.prepared / "development.inputs.jsonl")]
        root_text = next(t for t in texts if "PARENT_ROOT" in t)
        self.assertIn("([SCORE] log loss, [SCORE] log loss, [SCORE] log loss, [SCORE] log loss)", root_text)
        for leaked in ("0.42 log loss", ".41 log loss", "4.2e-1", "1.2E-01"):
            self.assertNotIn(leaked, root_text)
        self.assertIn("3-class log loss", root_text)  # metric name is not a score
        self.assertIn("C=0.42", root_text)  # unrelated numbers are left alone
        report = read_json(self.prepared / "leakage_report.json")["rows"]
        self.assertEqual(sum(r["score_replacements"] for r in report), 4)
        for suffix in ("\n# about 0.40 log loss", "\n# about .40 log loss", "\n# 4.0e-1 log loss", "\n# log loss = .42", "\n# log loss: 4.2e-1"):
            altered = copy.deepcopy(read_jsonl(self.prepared / "development.inputs.jsonl")[0])
            altered["payload"]["parent_context"]["text"] += suffix
            with self.assertRaises(DataError):
                validate_blind(altered)

    def test_leading_decimal_and_scientific_measured_results_quarantined(self):
        self.rows[0]["idea"] = "Variant achieved .41 on validation"
        self.rows[1]["idea"] = "Baseline had log loss = 4.2e-1"
        self.save_source()
        with self.assertRaises(DataError):
            self.prepare()  # all development rows quarantined -> no eligible development candidates
        self.rows[1]["idea"] = "Safe feature engineering idea"
        self.save_source()
        manifest = self.prepare()
        self.assertEqual(manifest["eligible_counts"]["development"], 1)
        report = (self.prepared / "leakage_report.json").read_text()
        self.assertNotIn(".41", report)
        self.assertIn("possible_measured_result_in_text", report)

    def test_cross_split_exact_duplicates_quarantined(self):
        self.rows[2]["idea"] = self.rows[0]["idea"]
        self.save_source()
        manifest = self.prepare()
        self.assertEqual(manifest["eligible_counts"], {"development": 1, "holdout": 3})

    def test_missing_parent_and_wrong_direction_fail_before_output(self):
        self.rows[1]["parent_node"] = "deadbeef"
        self.rows[1]["id"] = "spooky-fable/deadbeef->00000002"
        self.save_source()
        with self.assertRaises(DataError):
            self.prepare()
        self.assertFalse(self.prepared.exists())
        self.rows[1]["parent_node"] = "00000001"
        self.rows[1]["id"] = "spooky-fable/00000001->00000002"
        self.rows[0]["lower_is_better"] = False
        self.save_source()
        with self.assertRaises(DataError):
            self.prepare()

    def test_checksum_drift_and_missing_parent_source(self):
        with self.assertRaises(DataError):
            prepare(self.vendor, self.prepared, "0" * 64)
        (self.vendor / "data/code/spooky-fable/root/train.py").unlink()
        manifest = self.prepare()
        self.assertEqual(manifest["eligible_counts"]["development"], 1)

    def test_development_export_paired_record_score_not_parent_earlier_score(self):
        run = self.run_mock()
        path = self.work / "dev-outcomes.json"
        original_decode = json.JSONDecoder.decode
        def protected_decode(decoder, text, *args, **kwargs):
            if "HELDOUT_SECRET" in text:
                raise AssertionError("export read heldout outcome")
            return original_decode(decoder, text, *args, **kwargs)
        with patch.object(json.JSONDecoder, "decode", protected_decode):
            export_development_outcomes(self.vendor, self.prepared, self.run / "run_manifest.json", path)
        index = read_json(self.prepared / "private_index.json")["records"]
        child = next(r["candidate_id"] for r in index if r["split"] == "development" and r["level"] == 2)
        outcome = next(r for r in read_json(path)["rows"] if r["candidate_id"] == child)
        self.assertEqual(outcome["parent_log_loss"], "0.7")
        self.assertEqual(outcome["new_log_loss"], "0.6")
        self.assertEqual(run["split"], "development")

    def test_identical_payloads_no_reference_probability_and_independent_calls(self):
        manifest = self.run_mock()
        requests = read_jsonl(self.run / "requests.jsonl")
        self.assertEqual(manifest["api_calls"], 0)
        self.assertEqual(manifest["provider_calls"], 4 + 4 * 2 * 2)
        self.assertEqual(manifest["prior_information"], {"policy": "none_supplied", "empirical_rate": None, "reference_probability": None})
        self.assertTrue(all(r["history"] == [] and r["served_model_id"] is None for r in requests))
        for request in requests:
            # C's built-in prior (8/25 = 0.32, or legacy 46/125 = 0.368) must never reach a model, in any form.
            self.assertNotIn("prior_information", request["model_input"])
            text = json.dumps(request["model_input"])
            for leaked in ("8/25", "0.32", "46/125", "0.368"):
                self.assertNotIn(leaked, text)
        for model in manifest["model_ids"]:
            for cid in manifest["candidate_ids"]:
                direct = next(r for r in requests if r["kind"] == "direct" and r["model_id"] == model and r["candidate_id"] == cid)
                rating = next(r for r in requests if r["kind"] == "ratings" and r["model_id"] == model and r["candidate_id"] == cid)
                self.assertEqual(direct["model_input"]["blind_input"], rating["model_input"]["blind_input"])
        for row in read_jsonl(self.run / "predictions.jsonl"):
            self.assertEqual(row["arms"]["B"]["trace"]["evidence"], row["arms"]["C"]["trace"]["evidence"])
            self.assertEqual(row["ratings"], row["arms"]["B"]["trace"]["evidence"])
        verify_run(self.run)

    def test_runner_does_not_read_holdout_or_private_or_outcomes(self):
        self.prepare()
        original = Path.open
        def protected(path, *args, **kwargs):
            self.assertNotIn(path.name, {"holdout.inputs.jsonl", "private_index.json", "leakage_report.json", "expected_answers.json"})
            self.assertNotIn("outcome", path.name.casefold())
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", protected):
            manifest = run_offline(ROOT, self.prepared, self.run, MockProvider(self.spec), limit=2)
        self.assertFalse(manifest["outcomes_read"])

    def test_exactly_one_schema_only_repair(self):
        class Repair(MockProvider):
            def call(self, kind, model_id, model_input):
                if kind == "author":
                    return "{"
                if kind == "author_repair":
                    assert set(model_input["validator_only_repair"]) == {"error", "previous_spec", "instruction"}
                return super().call(kind, model_id, model_input)
        manifest = self.run_mock(Repair(self.spec))
        self.assertTrue(all(v["attempts"] == 2 and v["status"] == "ok" for v in manifest["authorship"].values()))
        counts = Counter(r["kind"] for r in read_jsonl(self.run / "requests.jsonl"))
        self.assertEqual(counts["author"], 4)
        self.assertEqual(counts["author_repair"], 4)

    def test_nonserializable_authorship_is_schema_failure_and_transport_is_not(self):
        class Nonfinite(MockProvider):
            def call(self, kind, model_id, model_input):
                return {"probability": float("nan")} if kind == "author" else super().call(kind, model_id, model_input)
        manifest = self.run_mock(Nonfinite(self.spec))
        self.assertTrue(all(v["attempts"] == 2 and v["status"] == "ok" for v in manifest["authorship"].values()))
        class Transport(MockProvider):
            def call(self, kind, model_id, model_input):
                if kind == "author":
                    raise RuntimeError("synthetic transport failure")
                return super().call(kind, model_id, model_input)
        other = run_offline(ROOT, self.prepared, self.work / "transport", Transport(self.spec), limit=1)
        self.assertTrue(all(v["attempts"] == 1 and v["status"] == "failed" for v in other["authorship"].values()))

    def test_mock_holdout_export_and_cli_holdout_are_rejected(self):
        self.run_mock()
        path = self.run / "run_manifest.json"
        manifest = read_json(path)
        manifest["split"] = "holdout"
        path.write_text(json.dumps(manifest))
        with self.assertRaises(DataError):
            export_development_outcomes(self.vendor, self.prepared, path, self.work / "no-outcomes.json")
        self.assertFalse((self.work / "no-outcomes.json").exists())
        result = subprocess.run([sys.executable, "-B", "-I", str(ROOT / "spooky.py"), "run", "--prepared", str(self.prepared), "--out", "runs/should-never-exist", "--split", "holdout"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid choice", result.stderr)

    def test_cli_runtime_guard_blocks_socket_creation_and_holdout_reads(self):
        self.prepare()
        code = """import runpy, socket, sys
from pathlib import Path
root=Path(sys.argv[1]); prepared=Path(sys.argv[2])
ns=runpy.run_path(str(root/'spooky.py'),run_name='audit')
ns['offline_guard']('run',prepared,prepared/'new-run')
blocked=0
try: socket.socket()
except RuntimeError: blocked+=1
try: (prepared/'holdout.inputs.jsonl').read_text()
except RuntimeError: blocked+=1
assert blocked==2
print('both blocked before access')
"""
        result = subprocess.run([sys.executable, "-B", "-I", "-c", code, str(ROOT), str(self.prepared)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("both blocked", result.stdout)

    def test_authorship_failure_never_substitutes_C(self):
        class Invalid(MockProvider):
            def call(self, kind, model_id, model_input):
                return "{}" if kind.startswith("author") else super().call(kind, model_id, model_input)
        manifest = self.run_mock(Invalid(self.spec))
        for row in read_jsonl(self.run / "predictions.jsonl"):
            self.assertEqual(row["arms"]["B"]["status"], "failed")
            self.assertNotIn("p_exact", row["arms"]["B"])
            self.assertEqual(row["arms"]["C"]["status"], "ok")
        self.assertTrue(all(v["attempts"] == 2 for v in manifest["authorship"].values()))
        answer = self.work / "synthetic.json"
        synthetic_outcomes(self.run, answer)
        result = score_run(self.run, answer, self.work / "scores.json")
        self.assertEqual(result["common_all_models_all_arms_n"], 0)
        self.assertTrue(all(m["arms"]["C"]["valid_n"] == 2 and m["arms"]["B"]["valid_n"] == 0 for m in result["models"].values()))

    def test_keep_flat_and_nonmonotone_first_valid_programs(self):
        raw = json.loads(self.spec)
        for node in raw["nodes"]:
            if node["kind"] == "observed":
                for row in node["cpt"].values():
                    row.update(low=0.2, medium=0.3, high=0.5)
        manifest = self.run_mock(MockProvider(json.dumps(raw)))
        self.assertTrue(all(a["attempts"] == 1 and a["diagnostics"]["constant_forecast"] for a in manifest["authorship"].values()))
        self.assertTrue(all(r["arms"]["B"]["p_exact"] == "2/5" for r in read_jsonl(self.run / "predictions.jsonl")))
        # A separate run with a nonmonotone yet valid program also needs no repair.
        raw = json.loads(self.spec)
        p = next(n for n in raw["nodes"] if n["name"] == "plausibility")["cpt"]["true"]
        p["low"], p["high"] = p["high"], p["low"]
        other = run_offline(ROOT, self.prepared, self.work / "nonmonotone", MockProvider(json.dumps(raw)), limit=1)
        self.assertTrue(all(a["status"] == "ok" and a["attempts"] == 1 for a in other["authorship"].values()))

    def test_response_validation_and_failed_rating_coverage(self):
        for bad in ({"probability": True}, {"probability": float("nan")}, {"probability": -0.1}, {"probability": 0.5, "extra": 1}):
            with self.assertRaises(ValueError):
                parse_direct(bad)
        with self.assertRaises(DataError):
            parse_ratings({"plausibility": "HIGH", "execution_risk": "low"})
        class BadRatings(MockProvider):
            def call(self, kind, model_id, model_input):
                return {"plausibility": "HIGH", "execution_risk": "low"} if kind == "ratings" else super().call(kind, model_id, model_input)
        self.run_mock(BadRatings(self.spec))
        rows = read_jsonl(self.run / "predictions.jsonl")
        self.assertTrue(all(r["arms"]["A"]["status"] == "ok" and r["arms"]["B"]["status"] == r["arms"]["C"]["status"] == "failed" for r in rows))

    def test_tampering_and_no_overwrites(self):
        self.run_mock()
        with self.assertRaises(DataError):
            run_offline(ROOT, self.prepared, self.run, MockProvider(self.spec), limit=1)
        path = self.run / "predictions.jsonl"
        path.write_text(path.read_text() + "\n")
        with self.assertRaises(DataError):
            verify_run(self.run)

    def test_ratings_and_program_are_saved_before_use(self):
        self.prepare()
        import spooky_runner
        original_infer = spooky_runner.infer
        def checked_infer(network, evidence, **kwargs):
            saved = read_jsonl(self.run / "ratings.jsonl")
            self.assertTrue(saved)
            self.assertEqual(saved[-1]["ratings"], evidence)
            return original_infer(network, evidence, **kwargs)
        class CheckFreeze(MockProvider):
            def call(provider, kind, model_id, model_input):
                if kind == "direct":
                    self.assertTrue(list(self.run.glob("authored-*.freeze.json")))
                return super().call(kind, model_id, model_input)
        with patch.object(spooky_runner, "infer", checked_infer):
            run_offline(ROOT, self.prepared, self.run, CheckFreeze(self.spec), limit=2)

    def test_synthetic_score_and_improve_subset(self):
        manifest = self.run_mock()
        answers = self.work / "synthetic.json"
        synthetic_outcomes(self.run, answers)
        result = score_run(self.run, answers, self.work / "score.json")
        self.assertFalse(result["scientific_results"])
        self.assertEqual(result["common_all_models_all_arms_n"], 2)
        self.assertTrue(all(sum(m["rating_bucket_counts"].values()) == 2 for m in result["models"].values()))
        self.assertTrue(all(m["improve_direction_subset"]["eligible_n"] == 1 for m in result["models"].values()))
        self.assertEqual(len(manifest["model_ids"]), 4)

    def test_approved_arm_c_baseline_and_protocol_settings(self):
        manifest = self.run_mock()
        fixed = read_json(self.run / "fixed.freeze.json")
        self.assertEqual(fixed["receipt"]["bindings"]["model_version"], "arm-c-baseline/1")
        grid = fixed["receipt"]["evidence_grid"]
        prior = sum(Fraction(row["improve_joint_mass_exact"]) for row in grid)
        self.assertEqual(prior, Fraction(8, 25))
        by_pair = {(row["evidence"]["plausibility"], row["evidence"]["execution_risk"]): Fraction(row["probability_exact"]) for row in grid}
        # Exact closed-form checks: P(sound|high)=6/7, P(exec_ok|low)=14/15; P(sound|low)=1/7, P(exec_ok|high)=7/25.
        self.assertEqual(by_pair[("high", "low")], Fraction(6, 7) * Fraction(14, 15) * Fraction(7, 10) + Fraction(6, 7) * Fraction(1, 15) * Fraction(1, 10) + Fraction(1, 7) * Fraction(14, 15) * Fraction(3, 20) + Fraction(1, 7) * Fraction(1, 15) * Fraction(1, 20))
        self.assertEqual(by_pair[("low", "high")], Fraction(1, 7) * Fraction(7, 25) * Fraction(7, 10) + Fraction(1, 7) * Fraction(18, 25) * Fraction(1, 10) + Fraction(6, 7) * Fraction(7, 25) * Fraction(3, 20) + Fraction(6, 7) * Fraction(18, 25) * Fraction(1, 20))
        models = read_json(ROOT / "config/models.json")
        protocol = read_json(ROOT / "config/offline_protocol.json")
        self.assertEqual(models["budget_cap_usd"], 30)
        self.assertFalse(models["prompt_caching_enabled"])
        self.assertFalse(models["network_execution_enabled"])
        self.assertEqual(protocol["budget_cap_usd"], 30)
        self.assertFalse(protocol["prompt_caching_enabled"])
        self.assertEqual(protocol["primary_evaluation_cohort"], "holdout_24")
        self.assertEqual(manifest["api_calls"], 0)


class MetricTests(unittest.TestCase):
    def test_exact_tie_averaging_matches_brute_force(self):
        rng = random.Random(3800)
        for n in range(1, 9):
            for iteration in range(20):
                keys = list(map(str, range(n)))
                ps = {key: Fraction(rng.randrange(3), 2) for key in keys}
                gains = {key: Fraction(rng.randrange(-3, 5), 10) for key in keys}
                k = min(3, n)
                ordered = sorted(keys, key=lambda key: ps[key], reverse=True)
                cutoff = ps[ordered[k-1]]
                fixed = [key for key in keys if ps[key] > cutoff]
                tied = [key for key in keys if ps[key] == cutoff]
                choices = list(combinations(tied, k-len(fixed)))
                expected = sum(max(gains[key] for key in fixed + list(t)) for t in choices) / len(choices)
                actual = tie_averaged_top_k(ps, gains)
                self.assertEqual(Fraction(actual["expected_best_gain"]["exact"]), expected, (n, iteration))
                self.assertEqual(Fraction(actual["regret_at_3"]["exact"]), max(gains.values())-expected)

    def test_tied_bucket_counts_and_partial_boundary(self):
        ps = {"a": Fraction(9, 10), "b": Fraction(1, 2), "c": Fraction(1, 2), "d": Fraction(1, 2)}
        gains = {"a": Fraction(-1), "b": Fraction(1), "c": Fraction(2), "d": Fraction(3)}
        m = tie_averaged_top_k(ps, gains)
        self.assertEqual(m["boundary_tie_size"], 3)
        self.assertEqual(m["boundary_slots"], 2)
        self.assertEqual(m["tied_candidates"], 3)
        self.assertEqual(Fraction(m["expected_best_gain"]["exact"]), Fraction(8, 3))

    def make_predictions(self):
        ids = ["x", "y", "z"]
        rows = [{"model_id": "model", "candidate_id": key, "ratings": {"plausibility": "medium", "execution_risk": "low"},
                 "arms": {arm: {"status": "ok", "p_exact": "1/2"} for arm in "ABC"}} for key in ids]
        outcomes = [{"candidate_id": key, "parent_log_loss": "0.5", "new_log_loss": value, "prompted_direction": "improve"}
                    for key, value in zip(ids, ("0.4", "0.5", "0.6"))]
        return ids, rows, outcomes

    def test_before_minus_after_and_ties_are_not_improvements(self):
        ids, rows, outcomes = self.make_predictions()
        for row in rows:
            for arm in "ABC":
                row["arms"][arm]["p_exact"] = "1" if row["candidate_id"] == "x" else "0"
        result = score(rows, outcomes, ["model"], ids)
        self.assertEqual(result["models"]["model"]["arms"]["A"]["matched_all_arms_pool"]["brier"]["exact"], "0")

    def test_missing_duplicate_or_nonfinite_outcomes_and_rows_rejected(self):
        ids, rows, outcomes = self.make_predictions()
        for invalid in (outcomes[:-1], outcomes + [outcomes[0]], [dict(outcomes[0], new_log_loss="NaN"), *outcomes[1:]]):
            with self.assertRaises(ValueError):
                score(rows, invalid, ["model"], ids)
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                score(invalid, outcomes, ["model"], ids)

    def test_matched_coverage_is_explicit_not_silent_dropping(self):
        ids, rows, outcomes = self.make_predictions()
        rows[0]["arms"]["B"] = {"status": "failed", "reason": "invalid_spec"}
        result = score(rows, outcomes, ["model"], ids)["models"]["model"]
        self.assertEqual(result["matched_all_arms_n"], 2)
        self.assertEqual(result["arms"]["A"]["own_valid_pool"]["n"], 3)
        self.assertEqual(result["arms"]["A"]["matched_all_arms_pool"]["n"], 2)
        self.assertEqual(result["arms"]["B"]["failed_n"], 1)


if __name__ == "__main__":
    unittest.main()
