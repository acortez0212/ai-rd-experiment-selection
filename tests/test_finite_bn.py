"""Exact known-answer, input-language, and freeze-integrity checks. Offline only."""

import copy
from dataclasses import FrozenInstanceError
from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finite_bn import (MAX_BYTES, RATINGS, SpecError, fixed_baseline_spec,
                       freeze_program, infer, parse_spec, verify_frozen)
import finite_bn


class FiniteBayesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "tests/fixtures/three_arm/authored_program.json").read_text()
        cls.raw = json.loads(cls.text)
        cls.expected = json.loads((ROOT / "tests/fixtures/three_arm/expected_answers.json").read_text())
        cls.network = parse_spec(cls.text)
        cls.fixed_text = fixed_baseline_spec((ROOT / "config/fixture_bayes.json").read_text())
        cls.bindings = {
            "model_id": "fixture/simulated-model", "model_version": "fictional-v1",
            "provider": "offline-fixture", "authorship_attempt": 1, "fixture_only": True,
            "rubric_sha256": "0" * 64, "protocol_sha256": "1" * 64,
            "evaluator_sha256": "2" * 64, "source_sha256": "3" * 64,
        }

    def mutate(self, change):
        raw = copy.deepcopy(self.raw)
        change(raw)
        return json.dumps(raw)

    def test_authored_nine_hand_calculations(self):
        for key, expected in self.expected["authored_probability_grid_exact"].items():
            p, r = key.split("|")
            with self.subTest(evidence=key):
                result = infer(self.network, {"plausibility": p, "execution_risk": r})
                self.assertEqual(Fraction(result["probability_exact"]), Fraction(expected))
                self.assertEqual(result["assignment_count"], 2)

    def test_probability_trace_and_joint_weights(self):
        result = infer(self.network, {"plausibility": "high", "execution_risk": "low"}, include_assignments=True)
        self.assertEqual(result["improve_joint_mass_exact"], "21/125")
        self.assertEqual(result["evidence_mass_exact"], "24/125")
        self.assertEqual(sum(Fraction(w["posterior_weight_exact"]) for w in result["assignments"]), 1)
        for world in result["assignments"]:
            weight = Fraction(1)
            for factor in world["factors"]:
                weight *= Fraction(factor["probability_exact"])
            self.assertEqual(weight, Fraction(world["joint_exact"]))

    def test_fixed_baseline_nine_closed_form_calculations(self):
        # Independent derivation for the initial model: LR(high/low)=6,
        # LR(medium)=1, and execution prior odds=7/3. No baseline-adapter CPTs
        # are used to derive these expected probabilities.
        plausibility_odds = {"low": Fraction(1, 6), "medium": Fraction(1), "high": Fraction(6)}
        risk_likelihood_ratio = {"low": Fraction(6), "medium": Fraction(1), "high": Fraction(1, 6)}
        fixed = parse_spec(self.fixed_text)
        for p in RATINGS:
            for r in RATINGS:
                s_odds = plausibility_odds[p]
                s = s_odds / (1 + s_odds)
                e_odds = Fraction(7, 3) * risk_likelihood_ratio[r]
                e = e_odds / (1 + e_odds)
                expected = s * e * Fraction(9, 10) + (s * (1-e) + (1-s) * e) * Fraction(1, 10) + (1-s) * (1-e) * Fraction(1, 50)
                actual = infer(fixed, {"plausibility": p, "execution_risk": r})
                self.assertEqual(Fraction(actual["probability_exact"]), expected)
        self.assertEqual(infer(fixed, {"plausibility": "high", "execution_risk": "low"})["probability_exact"], "3881/5250")

    def test_graph_choice_is_real_and_parent_order_is_respected(self):
        # A second legal orientation: rating roots -> target with a full 3x3
        # outcome table. This tests a different factorization from both fixtures.
        table = [[0.2, 0.15, 0.1], [0.5, 0.4, 0.3], [0.8, 0.7, 0.6]]
        nodes = [{"name": name, "kind": "observed", "parents": [],
                  "cpt": {"": {"low": 0.2, "medium": 0.3, "high": 0.5}}} for name in ("plausibility", "execution_risk")]
        cpt = {}
        for pi, p in enumerate(RATINGS):
            for ri, r in enumerate(RATINGS):
                value = table[pi][ri]
                cpt[f"{r}|{p}"] = {"false": round(1-value, 2), "true": value}
        nodes.append({"name": "improve", "kind": "target", "parents": ["execution_risk", "plausibility"], "cpt": cpt})
        network = parse_spec(json.dumps({"schema_version": 1, "task": "spooky", "nodes": nodes}))
        for pi, p in enumerate(RATINGS):
            for ri, r in enumerate(RATINGS):
                self.assertEqual(infer(network, {"plausibility": p, "execution_risk": r})["probability"], table[pi][ri])

    def test_all_nine_positive_and_global_mass_is_one_before_freeze(self):
        receipt = freeze_program(self.text, self.bindings)
        self.assertEqual(len(receipt["evidence_grid"]), 9)
        self.assertEqual(sum(Fraction(r["evidence_mass_exact"]) for r in receipt["evidence_grid"]), 1)
        self.assertEqual(receipt["hidden_nodes"], 0)

    def test_maximum_hidden_state_space(self):
        raw = json.loads(self.fixed_text)
        raw["nodes"].append({"name": "h2", "kind": "hidden", "parents": [], "cpt": {"": {"false": 0.5, "true": 0.5}}})
        network = parse_spec(json.dumps(raw))
        result = infer(network, {"plausibility": "high", "execution_risk": "low"})
        self.assertEqual(result["assignment_count"], 16)
        self.assertEqual(result["probability_exact"], "3881/5250")
        self.assertEqual(freeze_program(json.dumps(raw), self.bindings)["joint_mass_exact"], "1")

    def test_malformed_json_and_code_fences(self):
        for text in ("{", "null", "[]", "```json\n" + self.text + "\n```", self.text + " trailing"):
            with self.subTest(text=text[:20]), self.assertRaises(SpecError):
                parse_spec(text)

    def test_duplicate_json_keys_at_root_and_in_table(self):
        for text in (self.text.replace('"task": "spooky"', '"task": "spooky", "task": "spooky"'),
                     self.text.replace('"false": 0.6', '"false": 0.6, "false": 0.6', 1)):
            with self.assertRaisesRegex(SpecError, "duplicate JSON"):
                parse_spec(text)

    def test_unknown_keys_reject_code_paths_and_expressions(self):
        for key in ("code", "import", "tool", "file_path", "expression"):
            with self.subTest(key=key), self.assertRaises(SpecError):
                parse_spec(self.mutate(lambda raw: raw.update({key: "untrusted text"})))
        with self.assertRaises(SpecError):
            parse_spec(self.mutate(lambda raw: raw["nodes"][0].update({"extra": 1})))

    def test_unknown_or_duplicate_node_names(self):
        for change in (lambda raw: raw["nodes"][0].update(name="arbitrary_name"),
                       lambda raw: raw["nodes"].append(copy.deepcopy(raw["nodes"][0]))):
            with self.assertRaises(SpecError):
                parse_spec(self.mutate(change))

    def test_wrong_roles_task_version_and_missing_observations(self):
        changes = [lambda raw: raw["nodes"][0].update(kind="hidden"),
                   lambda raw: raw.update(task="taxi"), lambda raw: raw.update(schema_version=True),
                   lambda raw: raw["nodes"].pop()]
        for change in changes:
            with self.assertRaises(SpecError):
                parse_spec(self.mutate(change))

    def test_cycle_and_self_edge(self):
        for parents in (["execution_risk"], ["improve"]):
            with self.assertRaisesRegex(SpecError, "cyclic|self edge"):
                parse_spec(self.mutate(lambda raw: raw["nodes"][0].update(parents=parents)))

    def test_missing_duplicate_and_unsorted_parents(self):
        for parents in (["h0"], ["improve", "improve"], ["plausibility", "improve"]):
            with self.assertRaises(SpecError):
                parse_spec(self.mutate(lambda raw: raw["nodes"][2].update(parents=parents)))

    def test_node_and_parent_caps(self):
        raw = json.loads(self.fixed_text)
        for i in range(2):
            raw["nodes"].append({"name": f"h{i+2}", "kind": "hidden", "parents": [], "cpt": {"": {"false": 0.5, "true": 0.5}}})
        with self.assertRaises(SpecError):
            parse_spec(json.dumps(raw))
        with self.assertRaises(SpecError):
            parse_spec(self.mutate(lambda raw: raw["nodes"][2].update(parents=["h0", "h1", "improve", "plausibility"])))

    def test_missing_extra_and_wrong_cpt_rows(self):
        for change in (lambda raw: raw["nodes"][2]["cpt"].pop("true|high"),
                       lambda raw: raw["nodes"][2]["cpt"].update({"false|unknown": {"low": 0.1, "medium": 0.2, "high": 0.7}}),
                       lambda raw: raw["nodes"][0]["cpt"][""].update({"unknown": 0})):
            with self.assertRaises(SpecError):
                parse_spec(self.mutate(change))

    def test_incomplete_non_normalized_out_of_range_and_boolean_probabilities(self):
        for distribution in ({"false": 0.6}, {"false": 0.6, "true": 0.5}, {"false": -0.1, "true": 1},
                             {"false": 0, "true": 1.1}, {"false": False, "true": True}, {"false": "0.6", "true": 0.4}):
            with self.subTest(row=distribution), self.assertRaises(SpecError):
                parse_spec(self.mutate(lambda raw: raw["nodes"][0]["cpt"].update({"": distribution})))

    def test_numeric_lexical_bounds(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e-1", "0.1234567890123", "12345678901234567890"):
            with self.subTest(token=token), self.assertRaises(SpecError):
                parse_spec(self.text.replace('"false": 0.6', '"false": ' + token, 1))

    def test_size_depth_and_utf8_bounds(self):
        for text in (" " * (MAX_BYTES + 1), "[" * 9 + "0" + "]" * 9, "\ud800"):
            with self.assertRaises(SpecError):
                parse_spec(text)

    def test_zero_evidence_rejected_at_inference_and_freeze(self):
        raw = copy.deepcopy(self.raw)
        for row in raw["nodes"][1]["cpt"].values():
            row.update(low=0.5, medium=0.5, high=0)
        text = json.dumps(raw)
        network = parse_spec(text)  # Locally normalized CPTs are not enough.
        with self.assertRaisesRegex(SpecError, "zero evidence"):
            infer(network, {"plausibility": "high", "execution_risk": "low"})
        with self.assertRaisesRegex(SpecError, "zero evidence"):
            freeze_program(text, self.bindings)

    def test_positive_marginals_can_still_have_impossible_pairs(self):
        raw = copy.deepcopy(self.raw)
        for key, row in raw["nodes"][2]["cpt"].items():
            p = key.split("|")[1]
            row.update({r: int(r == p) for r in RATINGS})
        text = json.dumps(raw)
        network = parse_spec(text)
        # Every rating has positive marginal support, but mixed pairs cannot occur.
        for r in RATINGS:
            self.assertGreater(Fraction(infer(network, {"plausibility": r, "execution_risk": r})["evidence_mass_exact"]), 0)
        with self.assertRaisesRegex(SpecError, "zero evidence"):
            freeze_program(text, self.bindings)

    def test_invalid_evidence(self):
        for evidence in ({}, {"plausibility": "high"}, {"plausibility": "HIGH", "execution_risk": "low"},
                         {"plausibility": "high", "execution_risk": "low", "outcome": 1}):
            with self.assertRaises(SpecError):
                infer(self.network, evidence)

    def test_canonical_hash_ignores_formatting_node_order_and_trailing_zeros(self):
        raw = copy.deepcopy(self.raw)
        raw["nodes"].reverse()
        reordered = parse_spec(json.dumps(raw, sort_keys=True))
        self.assertEqual(self.network.spec_sha256, reordered.spec_sha256)
        self.assertEqual(self.network.spec_sha256, parse_spec(self.text.replace("0.6", "0.600")).spec_sha256)
        self.assertEqual(self.network.canonical_json, parse_spec(self.network.canonical_json).canonical_json)

    def test_immutable_network_representation(self):
        with self.assertRaises(FrozenInstanceError):
            self.network.spec_sha256 = "changed"
        self.assertIsInstance(self.network.nodes[0].rows, tuple)

    def test_frozen_model_version_provider_and_contract_bindings(self):
        receipt = freeze_program(self.text, self.bindings)
        self.assertEqual(verify_frozen(self.text, receipt, self.bindings).spec_sha256, self.network.spec_sha256)
        for key in self.bindings:
            changed = dict(self.bindings)
            changed[key] = (False if key == "fixture_only" else 2 if key == "authorship_attempt" else "f" * 64 if key.endswith("sha256") else "different")
            with self.subTest(binding=key), self.assertRaises(SpecError):
                verify_frozen(self.text, receipt, changed)

    def test_freeze_rejects_program_or_receipt_tampering(self):
        receipt = freeze_program(self.text, self.bindings)
        for text in (self.text + "\n", self.text.replace('"false": 0.6, "true": 0.4', '"false": 0.5, "true": 0.5')):
            with self.assertRaises(SpecError):
                verify_frozen(text, receipt, self.bindings)
        for change in (lambda r: r.update(format_version=True), lambda r: r.update(extra="unknown"),
                       lambda r: r["evidence_grid"][0].update(probability=0.123)):
            altered = copy.deepcopy(receipt)
            change(altered)
            with self.assertRaises(SpecError):
                verify_frozen(self.text, altered, self.bindings)

    def test_hand_calculated_three_arm_brier_values(self):
        for arm, probability in self.expected["probabilities_exact"].items():
            self.assertEqual((1 - Fraction(probability)) ** 2, Fraction(self.expected["brier_exact"][arm]))

    def test_protocol_bounds_match_the_interpreter(self):
        protocol = json.loads((ROOT / "config/three_arm_protocol.json").read_text())
        language = protocol["language"]
        for key, actual in {
            "version": finite_bn.VERSION, "max_utf8_bytes": finite_bn.MAX_BYTES,
            "max_json_depth": finite_bn.MAX_DEPTH, "max_hidden_binary_nodes": finite_bn.MAX_HIDDEN,
            "max_parents_per_node": finite_bn.MAX_PARENTS, "max_decimal_places": finite_bn.MAX_DECIMALS,
        }.items():
            self.assertEqual(language[key], actual)

    def test_exact_decimal_normalization_and_legal_endpoints(self):
        for row in ({"false": 0.999999999999, "true": 0.000000000001}, {"false": 0, "true": 1}):
            # Write the small probability in the required plain-decimal form.
            text = self.mutate(lambda raw: raw["nodes"][0]["cpt"].update({"": row})).replace("1e-12", "0.000000000001")
            receipt = freeze_program(text, self.bindings)
            self.assertEqual(receipt["joint_mass_exact"], "1")
        self.assertTrue(receipt["diagnostics"]["constant_forecast"])
        bad = self.mutate(lambda raw: raw["nodes"][0]["cpt"].update({"": {"false": 0.6, "true": 0.399999999999}}))
        with self.assertRaisesRegex(SpecError, "exactly one"):
            parse_spec(bad)


if __name__ == "__main__":
    unittest.main()
