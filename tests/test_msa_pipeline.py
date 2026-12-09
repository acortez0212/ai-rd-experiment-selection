"""Offline unit tests for Study 2 (Sequential MSA on Leaf Classification).

Uses strictly synthetic temporary vendor data and mocked HTTP/provider calls.
Never touches real vendor outcomes or makes network calls.
"""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msa_bn import (MsaSpecError, check_observed_schema_preserved, freeze_msa_program,
                    infer_msa, parse_msa_spec, verify_frozen_msa)
from msa_data import (LEAF_TREES, export_msa_outcomes, load_single_level1_outcome, prepare_leaf)
from msa_report import generate_msa_report
from msa_runner import (MSA_SOURCES, MockMsaProvider, run_msa, score_msa_run,
                        synthetic_msa_outcomes, verify_msa_run)
from openrouter_client import OpenRouterProvider
from spooky_data import DataError, checksum, read_json, read_jsonl


class MsaBnTests(unittest.TestCase):
    def setUp(self):
        self.mock = MockMsaProvider()
        self.spec0 = self.mock._base_spec(shift=0.0, add_hidden=False)
        self.spec1 = self.mock._base_spec(shift=0.05, revision_note="Added latent headroom h0.", add_hidden=True)

    def test_parse_infer_freeze_and_hidden_revision(self):
        net0 = parse_msa_spec(self.spec0, expected_task="leaf")
        net1 = parse_msa_spec(self.spec1, expected_task="leaf")
        check_observed_schema_preserved(net0, net1)
        r0 = infer_msa(net0, {"mechanism_direction": "helpful", "overfit_risk": "low"})
        self.assertEqual(Fraction(r0["probability_exact"]), Fraction(81, 100))
        r1 = infer_msa(net1, {"mechanism_direction": "helpful", "overfit_risk": "low"})
        self.assertEqual(r1["assignment_count"], 4)  # 2 hidden x 2 target
        bindings = {
            "model_id": "test/model", "model_version": "v1", "provider": "mock",
            "tree_id": "t_0123456789ab", "stage": "m1", "attempt": 1, "fixture_only": True,
            "protocol_sha256": "0" * 64, "evaluator_sha256": "1" * 64,
            "source_sha256": checksum_bytes(self.spec1.encode()),
        }
        receipt = freeze_msa_program(self.spec1, bindings, expected_task="leaf")
        self.assertEqual(receipt["hidden_nodes"], 1)
        self.assertEqual(receipt["evidence_grid_size"], 6)
        self.assertEqual(receipt["revision_note"], "Added latent headroom h0.")
        verify_frozen_msa(self.spec1, receipt, bindings, expected_task="leaf")

    def test_rejects_schema_drift_and_oversized_grid(self):
        net0 = parse_msa_spec(self.spec0, expected_task="leaf")
        altered = json.loads(self.spec0)
        altered["observed_schema"][0]["states"] = ["bad", "ok", "good"]
        altered["observed_schema"][0]["state_definitions"] = {"bad": "b", "ok": "o", "good": "g"}
        altered["nodes"][0]["cpt"] = {"": {"bad": 0.3, "ok": 0.4, "good": 0.3}}
        altered["nodes"][2]["cpt"] = {
            f"{m}|{o}": {"false": 0.5, "true": 0.5}
            for m in ("bad", "ok", "good") for o in ("low", "high")
        }
        net_bad = parse_msa_spec(json.dumps(altered), expected_task="leaf")
        with self.assertRaises(MsaSpecError):
            check_observed_schema_preserved(net0, net_bad)

        # Product 5^4 = 625 > 125 must fail.
        big = {
            "schema_version": 2, "task": "leaf",
            "observed_schema": [
                {"name": f"v{i}", "question": "q", "states": ["a", "b", "c", "d", "e"],
                 "state_definitions": {s: s for s in ("a", "b", "c", "d", "e")}}
                for i in range(4)
            ],
            "nodes": [],
        }
        with self.assertRaises(MsaSpecError):
            parse_msa_spec(json.dumps(big), expected_task="leaf")


def checksum_bytes(data):
    from hashlib import sha256
    return sha256(data).hexdigest()


class MsaPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.root = self.work / "repo"
        for rel in MSA_SOURCES:
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
        # Keep a disabled root (for mock) and enable live in self.root.
        models = read_json(self.root / "config/models.json")
        models["network_execution_enabled"] = True
        models["paid_calls_authorized"] = True
        models["request_limit"] = 400
        models["budget_cap_usd"] = 30
        for m in models["models"]:
            m["enabled"] = True
        (self.root / "config/models.json").write_text(json.dumps(models, indent=2) + "\n")

        # Synthetic 3-tree leaf vendor: 2 L1 + 2 L2 per tree (4 dev, 8 holdout).
        self.vendor = self.work / "vendor"
        (self.vendor / "data").mkdir(parents=True)
        rows = []
        for ti, tree in enumerate(LEAF_TREES):
            for l1_i in (1, 2):
                n1 = f"{ti*16 + l1_i:08x}"
                rows.append({
                    "id": f"{tree}/root->{n1}", "tree": tree, "task_short": "leaf", "node": n1,
                    "parent_node": "root", "level": 1, "metric": "multi-class log loss", "lower_is_better": True,
                    "writer": f"Writer {ti}", "title": f"L1 idea {ti}-{l1_i}",
                    "idea": f"Add standardized margin-texture interaction {ti}-{l1_i}.",
                    "parent_score": 0.80, "new_score": 0.72 if l1_i == 1 else 0.85,
                    "prompted_direction": "improve" if l1_i == 1 else "worsen",
                    "change_sigma": 1.0, "in_main_results": True,
                })
                n2 = f"{ti*16 + 8 + l1_i:08x}"
                rows.append({
                    "id": f"{tree}/{n1}->{n2}", "tree": tree, "task_short": "leaf", "node": n2,
                    "parent_node": n1, "level": 2, "metric": "multi-class log loss", "lower_is_better": True,
                    "writer": f"Writer {ti}", "title": f"L2 idea {ti}-{l1_i}",
                    "idea": f"Tune L2 regularization on branch {ti}-{l1_i}.",
                    "parent_score": 0.75, "new_score": 0.68 if l1_i == 1 else 0.82,
                    "prompted_direction": "improve" if l1_i == 1 else "worsen",
                    "change_sigma": 1.0, "in_main_results": True,
                })
                for pnode in ("root", n1):
                    d = self.vendor / "data/code" / tree / pnode
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "train.py").write_text(f'"""Baseline (~0.45 log loss) for {tree} {pnode}."""\nx = 1\n')
        src = self.vendor / "data/ideas.jsonl"
        src.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.prepared = self.work / "prepared-leaf"
        prepare_leaf(self.vendor, self.prepared, checksum(src), salt="msa-test-salt")

    def test_causal_level1_observer_blocks_unpredicted_and_level2(self):
        idx = read_json(self.prepared / "private_index.json")["records"]
        l1 = next(r["candidate_id"] for r in idx if r["split"] == "holdout" and r["level"] == 1)
        l2 = next(r["candidate_id"] for r in idx if r["split"] == "holdout" and r["level"] == 2)
        with self.assertRaises(DataError):
            load_single_level1_outcome(self.vendor, self.prepared, "holdout", l1, set())
        with self.assertRaises(DataError):
            load_single_level1_outcome(self.vendor, self.prepared, "holdout", l2, {l2})
        obs = load_single_level1_outcome(self.vendor, self.prepared, "holdout", l1, {l1})
        self.assertIn("gain_exact", obs)
        self.assertNotIn("prompted_direction", obs)

    def test_mock_sequential_msa_run_with_repair_and_report(self):
        out = self.work / "mock-msa"
        manifest = run_msa(ROOT, self.prepared, out, MockMsaProvider(fail_first_revision=True), mode="mock", split="development")
        self.assertEqual(manifest["api_calls"], 0)
        self.assertFalse(manifest["level2_outcomes_read"])
        # Verify m0 -> m1 (repaired on attempt 2) -> m2 chain exists for every model.
        for m in manifest["model_ids"]:
            tid = manifest["tree_ids"][0]
            stages = manifest["synthesis"][m][tid]
            self.assertEqual(stages["m0"]["status"], "ok")
            self.assertEqual(stages["m1"]["attempts"], 2)
            self.assertEqual(stages["m2"]["hidden_nodes"], 1)
        verify_msa_run(out, root=ROOT)
        syn = self.work / "syn.json"
        synthetic_msa_outcomes(out, syn, root=ROOT)
        sc = score_msa_run(out, syn, self.work / "scores.json", root=ROOT)
        self.assertFalse(sc["scientific_results"])
        self.assertEqual(sc["pool_counts"]["level_2"], 2)
        rep = generate_msa_report(out, self.work / "scores.json", self.work / "report.md")
        self.assertIn("Sequential Model Synthesis & Revision Trajectory", rep.read_text())

    def test_live_sequential_holdout_end_to_end_and_gate(self):
        cfg = read_json(self.root / "config/models.json")
        prompts = read_json(ROOT / "config/prompts_v1.json")
        mock = MockMsaProvider()

        def fake_http(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            content, _ = mock.call_messages(payload["messages"], payload["model"])
            resp = {
                "id": "gen-msa", "model": payload["model"], "provider": "mock-or",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 200, "total_tokens": 700, "cost": 0.01},
            }
            return 200, json.dumps(resp)

        provider = OpenRouterProvider(cfg, prompts, api_key="sk-or-v1-test", opener=fake_http, sleep=lambda _: None)
        # Holdout must reject partial level2_limit.
        with self.assertRaises(DataError):
            run_msa(self.root, self.prepared, self.work / "bad-holdout", provider, mode="live", split="holdout", vendor=self.vendor, level2_limit=1)

        out = self.work / "live-msa-holdout"
        manifest = run_msa(self.root, self.prepared, out, provider, mode="live", split="holdout", vendor=self.vendor)
        self.assertTrue(manifest["holdout_complete_pool"])
        self.assertFalse(manifest["level2_outcomes_read"])
        self.assertEqual(len(manifest["tree_ids"]), 2)
        self.assertEqual(len(manifest["candidate_ids"]), 8)
        verify_msa_run(out, root=self.root)

        outcomes_path = self.work / "holdout-outcomes.json"
        n = export_msa_outcomes(self.vendor, self.prepared, out / "run_manifest.json", outcomes_path, expected_split="holdout", root=self.root)
        self.assertEqual(n, 8)
        scores_path = self.work / "scores.json"
        scored = score_msa_run(out, outcomes_path, scores_path, root=self.root)
        self.assertTrue(scored["scientific_results"])
        self.assertEqual(scored["pool_counts"]["common_level_2"], 4)
        rep = generate_msa_report(out, scores_path, self.work / "report.md")
        text = rep.read_text()
        self.assertIn("Scientific results:** `True`", text)
        self.assertIn("Authored Observed Variable Usage", text)

    def test_resume_after_interrupt_skips_completed_work_and_passes_gate(self):
        cfg = read_json(self.root / "config/models.json")
        prompts = read_json(ROOT / "config/prompts_v1.json")
        mock = MockMsaProvider()
        counter = [0]

        def make_provider(stop_after=None):
            def opener(request, timeout):
                counter[0] += 1
                if stop_after is not None and counter[0] > stop_after:
                    raise KeyboardInterrupt("simulated interrupt")
                payload = json.loads(request.data.decode("utf-8"))
                content, _ = mock.call_messages(payload["messages"], payload["model"])
                return 200, json.dumps({
                    "id": "gen-res", "model": payload["model"], "provider": "mock-or",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300, "cost": 0.01},
                })
            return OpenRouterProvider(cfg, prompts, api_key="sk-or-v1-test", opener=opener, sleep=lambda _: None)

        out = self.work / "resumed-holdout"
        with self.assertRaises(KeyboardInterrupt):
            run_msa(self.root, self.prepared, out, make_provider(stop_after=15), mode="live", split="holdout", vendor=self.vendor)
        self.assertFalse((out / "run_manifest.json").exists())
        manifest = run_msa(self.root, self.prepared, out, make_provider(stop_after=None), mode="live", split="holdout", vendor=self.vendor, resume=True)
        self.assertTrue(manifest["resumed_from_checkpoint"])
        self.assertTrue(manifest["holdout_complete_pool"])
        verify_msa_run(out, root=self.root)
        n = export_msa_outcomes(self.vendor, self.prepared, out / "run_manifest.json", self.work / "resumed-outcomes.json", expected_split="holdout", root=self.root)
        self.assertEqual(n, 8)


if __name__ == "__main__":
    unittest.main()
