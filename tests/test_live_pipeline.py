"""Offline tests for OpenRouter transport, live runner, 5B holdout gate, and reports.

Uses only synthetic temporary vendor data and mocked HTTP responses. Never makes
real network requests or reads real vendor outcomes.
"""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from openrouter_client import (BudgetExceededError, OpenRouterProvider, TransportError,
                               check_openrouter_models, redact_secrets, render_messages)
from spooky_data import (DataError, TREES, checksum, export_development_outcomes,
                         export_holdout_outcomes, prepare, read_json, read_jsonl)
from spooky_report import generate_report
from spooky_runner import (LIVE_SOURCES, MockProvider, run_live, run_offline,
                           score_run, verify_live_run)


class LivePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        # Build a clean isolated root copy so repo config/models.json stays disabled.
        self.root = self.work / "repo"
        for rel in LIVE_SOURCES:
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
        # Enable live mode ONLY inside the isolated temp root.
        models = read_json(self.root / "config/models.json")
        models["network_execution_enabled"] = True
        models["paid_calls_authorized"] = True
        models["request_limit"] = 200
        models["budget_cap_usd"] = 30
        for entry in models["models"]:
            entry["enabled"] = True
        (self.root / "config/models.json").write_text(json.dumps(models, indent=2) + "\n")

        # Build synthetic 3-tree vendor data (2 dev + 4 holdout rows).
        self.vendor = self.work / "vendor"
        (self.vendor / "data").mkdir(parents=True)
        self.rows = []
        for ti, tree in enumerate(TREES):
            for depth in (1, 2):
                node = f"{ti*16+depth:08x}"
                parent = "root" if depth == 1 else f"{ti*16+1:08x}"
                self.rows.append({
                    "id": f"{tree}/{parent}->{node}", "tree": tree, "task_short": "spooky", "node": node,
                    "parent_node": parent, "level": depth, "metric": "3-class log loss", "lower_is_better": True,
                    "writer": f"Writer {ti}", "title": f"Variant {ti*2+depth}",
                    "idea": f"Add character n-gram feature family {ti*2+depth}.",
                    "parent_score": 0.65, "new_score": 0.55 if depth == 1 else 0.70,
                    "prompted_direction": "improve" if depth == 1 else "worsen",
                    "change_sigma": 2.0, "in_main_results": True,
                })
                folder = self.vendor / "data/code" / tree / parent
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "train.py").write_text(f"# Synthetic parent {tree} {parent}\nx = 1\n")
        source = self.vendor / "data/ideas.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        self.prepared = self.work / "prepared"
        prepare(self.vendor, self.prepared, checksum(source), salt="live-test-salt")
        self.authored_spec = (ROOT / "tests/fixtures/three_arm/authored_program.json").read_text()

    def _make_fake_opener(self, *, cost_per_call=0.05, fail_status=None, fail_count=0, malformed_author_once=False):
        calls = []
        state = {"failures": 0, "bad_author": set()}

        def opener(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            calls.append({"url": request.full_url, "headers": dict(request.header_items()), "payload": payload})
            if fail_status is not None and state["failures"] < fail_count:
                state["failures"] += 1
                return fail_status, json.dumps({"error": "rate_limited"})
            user_body = json.loads(payload["messages"][1]["content"])
            if "json_contract" in user_body:
                if malformed_author_once and payload["model"] not in state["bad_author"] and "validator_only_repair" not in user_body:
                    state["bad_author"].add(payload["model"])
                    content = "{invalid json"
                else:
                    content = self.authored_spec
            elif "rubric" in user_body:
                content = json.dumps({"plausibility": "high", "execution_risk": "low"})
            else:
                content = json.dumps({"probability": 0.65})
            response = {
                "id": f"gen-{len(calls):04d}",
                "model": payload["model"] + ":rev-test",
                "provider": "mock-openrouter-provider",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 300,
                    "total_tokens": 1500,
                    "completion_tokens_details": {"reasoning_tokens": 220},
                    "cost": cost_per_call,
                },
            }
            return 200, json.dumps(response)

        return opener, calls

    def test_client_refuses_disabled_repo_config_and_enforces_no_caching_or_fallback(self):
        repo_cfg = read_json(ROOT / "config/models.json")
        prompts = read_json(ROOT / "config/prompts_v1.json")
        with self.assertRaises(DataError):
            OpenRouterProvider(repo_cfg, prompts, api_key="sk-or-v1-testsecret")

        cfg = read_json(self.root / "config/models.json")
        cfg["prompt_caching_enabled"] = True
        with self.assertRaises(DataError):
            OpenRouterProvider(cfg, prompts, api_key="sk-or-v1-testsecret")

        cfg["prompt_caching_enabled"] = False
        cfg["provider_fallback_enabled"] = True
        with self.assertRaises(DataError):
            OpenRouterProvider(cfg, prompts, api_key="sk-or-v1-testsecret")

    def test_client_sends_no_fallback_no_caching_and_redacts_secrets(self):
        cfg = read_json(self.root / "config/models.json")
        prompts = read_json(self.root / "config/prompts_v1.json")
        opener, calls = self._make_fake_opener(cost_per_call=0.04)
        secret = "sk-or-v1-supersecretkey123456"
        provider = OpenRouterProvider(cfg, prompts, api_key=secret, opener=opener, sleep=lambda _: None)
        content, meta = provider.call_with_meta("direct", cfg["models"][0]["model_id"], {"blind_input": {"proposal": {"title": "t", "idea": "i"}}})
        self.assertEqual(json.loads(content), {"probability": 0.65})
        self.assertEqual(meta["reasoning_tokens"], 220)
        self.assertEqual(meta["cost_usd"], "0.04")
        sent = calls[0]["payload"]
        self.assertEqual(sent["provider"], {"allow_fallbacks": False, "require_parameters": True})
        self.assertNotIn("temperature", sent)
        self.assertNotIn("usage", sent)
        self.assertEqual(sent["max_tokens"], 16384)
        self.assertEqual(sent["reasoning"], {"effort": "medium"})
        self.assertNotIn("cache_control", json.dumps(sent))
        self.assertNotIn("8/25", json.dumps(sent))
        self.assertNotIn("0.32", json.dumps(sent))
        # Verify secret redaction on non-retryable HTTP errors.
        redacted = redact_secrets(f"Authorization: Bearer {secret} failed", secret)
        self.assertNotIn(secret, redacted)
        self.assertIn("[REDACTED]", redacted)

        def fail_401(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)
        bad_provider = OpenRouterProvider(cfg, prompts, api_key=secret, opener=fail_401, sleep=lambda _: None)
        with self.assertRaises(TransportError) as ctx:
            bad_provider.call_with_meta("direct", cfg["models"][0]["model_id"], {"blind_input": {"proposal": {"title": "t", "idea": "i"}}})
        self.assertNotIn(secret, str(ctx.exception))

    def test_client_retries_transient_429_and_enforces_budget_cap(self):
        cfg = read_json(self.root / "config/models.json")
        cfg["budget_cap_usd"] = 0.08
        prompts = read_json(self.root / "config/prompts_v1.json")
        sleeps = []
        opener, calls = self._make_fake_opener(cost_per_call=0.05, fail_status=429, fail_count=2)
        provider = OpenRouterProvider(cfg, prompts, api_key="sk-or-v1-test", opener=opener, sleep=sleeps.append)
        _, meta = provider.call_with_meta("direct", cfg["models"][0]["model_id"], {"blind_input": {"proposal": {"title": "t", "idea": "i"}}})
        self.assertEqual(meta["transport_attempts"], 3)
        self.assertEqual(sleeps, [2.0, 4.0])
        # Second call pushes spend from 0.05 -> 0.10 >= 0.08 cap.
        provider.call_with_meta("direct", cfg["models"][0]["model_id"], {"blind_input": {"proposal": {"title": "t", "idea": "i"}}})
        # Third call must be blocked BEFORE sending any HTTP request.
        count_before = len(calls)
        with self.assertRaises(BudgetExceededError):
            provider.call_with_meta("direct", cfg["models"][0]["model_id"], {"blind_input": {"proposal": {"title": "t", "idea": "i"}}})
        self.assertEqual(len(calls), count_before)

    def test_check_openrouter_models_zero_cost_catalog_lookup(self):
        cfg = read_json(ROOT / "config/models.json")
        fake_catalog = {
            "data": [
                {"id": m["model_id"], "context_length": 200000,
                 "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                 "supported_parameters": ["max_tokens", "reasoning"]}
                for m in cfg["models"]
            ]
        }
        result = check_openrouter_models(cfg, opener=lambda req, t: (200, json.dumps(fake_catalog)))
        self.assertEqual(result["paid_calls"], 0)
        self.assertTrue(all(m["available_on_openrouter"] and "reasoning" in m["supported_parameters"] for m in result["models"]))

    def test_live_holdout_rejects_partial_limit_and_gates_reveal_until_complete(self):
        cfg = read_json(self.root / "config/models.json")
        prompts = read_json(self.root / "config/prompts_v1.json")
        opener, _ = self._make_fake_opener(cost_per_call=0.02, malformed_author_once=True)
        provider = OpenRouterProvider(cfg, prompts, api_key="sk-or-v1-test", opener=opener, sleep=lambda _: None)

        # Partial holdout limit must be rejected.
        with self.assertRaises(DataError):
            run_live(self.root, self.prepared, self.work / "partial-holdout", provider, split="holdout", limit=2)

        # Mock dev run must NEVER unlock holdout outcomes.
        mock_dir = self.work / "mock-dev"
        run_offline(ROOT, self.prepared, mock_dir, MockProvider(self.authored_spec), limit=2)
        with self.assertRaises(DataError):
            export_holdout_outcomes(self.vendor, self.prepared, mock_dir / "run_manifest.json", self.work / "no-holdout.json")

        # Complete live holdout run (all 4 holdout candidates x 4 models, with 1 schema repair each).
        holdout_dir = self.work / "live-holdout"
        manifest = run_live(self.root, self.prepared, holdout_dir, provider, split="holdout")
        self.assertTrue(manifest["holdout_complete_pool"])
        self.assertEqual(manifest["split"], "holdout")
        self.assertEqual(len(manifest["candidate_ids"]), 4)
        self.assertEqual(manifest["api_calls"], 4 * 2 + 4 * 4 * 2)  # 2 author attempts + 2 calls per candidate
        self.assertTrue(all(a["attempts"] == 2 and a["status"] == "ok" for a in manifest["authorship"].values()))
        verify_live_run(holdout_dir, root=self.root)

        # Tampering with predictions must block holdout reveal.
        pred_path = holdout_dir / "predictions.jsonl"
        original_preds = pred_path.read_text()
        pred_path.write_text(original_preds + "\n")
        with self.assertRaises(DataError):
            export_holdout_outcomes(self.vendor, self.prepared, holdout_dir / "run_manifest.json", self.work / "tampered.json", root=self.root)
        pred_path.write_text(original_preds)

        # Valid complete holdout run unlocks holdout outcomes, scores with scientific_results=True, and writes report.md.
        outcomes_path = self.work / "holdout-outcomes.json"
        n = export_holdout_outcomes(self.vendor, self.prepared, holdout_dir / "run_manifest.json", outcomes_path, root=self.root)
        self.assertEqual(n, 4)
        scores_path = self.work / "holdout-scores.json"
        scored = score_run(holdout_dir, outcomes_path, scores_path, root=self.root)
        self.assertTrue(scored["scientific_results"])
        self.assertEqual(scored["split"], "holdout")
        self.assertEqual(scored["common_all_models_all_arms_n"], 4)

        report_path = self.work / "report.md"
        generate_report(holdout_dir, scores_path, report_path)
        report_text = report_path.read_text()
        self.assertIn("Spooky Experiment Report (live / holdout)", report_text)
        self.assertIn("Scientific results:** `True`", report_text)
        self.assertIn("Token Usage & Cost", report_text)
        self.assertIn("Arm B Authored Programs & Coverage", report_text)

    def test_live_dev_pilot_policy_5b_allows_dev_export_only(self):
        cfg = read_json(self.root / "config/models.json")
        prompts = read_json(self.root / "config/prompts_v1.json")
        opener, _ = self._make_fake_opener(cost_per_call=0.01)
        provider = OpenRouterProvider(cfg, prompts, api_key="sk-or-v1-test", opener=opener, sleep=lambda _: None)
        dev_dir = self.work / "live-dev"
        manifest = run_live(self.root, self.prepared, dev_dir, provider, split="development", limit=1)
        self.assertFalse(manifest["holdout_complete_pool"])
        # Dev export succeeds on live dev pilot (5B), while holdout export rejects it.
        dev_outcomes = self.work / "dev-outcomes.json"
        n = export_development_outcomes(self.vendor, self.prepared, dev_dir / "run_manifest.json", dev_outcomes, root=self.root)
        self.assertEqual(n, 1)
        with self.assertRaises(DataError):
            export_holdout_outcomes(self.vendor, self.prepared, dev_dir / "run_manifest.json", self.work / "bad.json", root=self.root)
        scored = score_run(dev_dir, dev_outcomes, self.work / "dev-scores.json", root=self.root)
        self.assertTrue(scored["scientific_results"])
        self.assertEqual(scored["split"], "development")

    def test_cli_live_guard_blocks_vendor_private_other_split_and_subprocesses(self):
        code = """import runpy, subprocess, sys
from pathlib import Path
root=Path(sys.argv[1]); prepared=Path(sys.argv[2])
ns=runpy.run_path(str(root/'spooky.py'),run_name='audit')
ns['offline_guard']('run-live', prepared, prepared/'new-live', split='holdout')
blocked=0
for fn in (
    lambda: (prepared/'development.inputs.jsonl').read_text(),
    lambda: (prepared/'private_index.json').read_text(),
    lambda: (prepared/'leakage_report.json').read_text(),
    lambda: subprocess.Popen(['true']),
):
    try: fn()
    except RuntimeError: blocked += 1
assert blocked == 4, f'expected 4 blocks, got {blocked}'
print('live guards enforced')
"""
        result = subprocess.run([sys.executable, "-B", "-I", "-c", code, str(ROOT), str(self.prepared)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("live guards enforced", result.stdout)


if __name__ == "__main__":
    unittest.main()
