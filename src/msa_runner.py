"""Study 2 sequential MSA orchestrator, verifier, and exact 4-arm scorer (A1, A2, B1, B2)."""
from collections import Counter, defaultdict
import copy
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from msa_bn import (MsaSpecError, check_observed_schema_preserved, freeze_msa_program,
                    infer_msa, parse_msa_spec, verify_frozen_msa)
from msa_data import (load_msa_prepared, load_single_level1_outcome)
from spooky_data import (canonical, checksum, loads, read_json, read_jsonl, require,
                         write_json, write_jsonl)
from spooky_eval import number, shown, tie_averaged_top_k
from spooky_runner import parse_direct

MSA_RUN_VERSION = "msa-leaf-run/1"
MSA_ARMS = ("A1", "A2", "B1", "B2")
MSA_SOURCES = (
    "config/models.json", "config/msa_leaf_protocol.json", "config/msa_prompts_v1.json",
    "src/msa_bn.py", "src/msa_data.py", "src/msa_runner.py", "src/msa_report.py",
    "src/openrouter_client.py", "src/spooky_data.py", "src/spooky_eval.py",
    "src/spooky_runner.py", "msa.py",
)


def render_msa_messages(kind, payload, prompts):
    require(prompts.get("version") == "msa-prompts/1", "unsupported MSA prompt version")
    require(prompts.get("prompt_caching_enabled") is False, "prompt caching must remain disabled")
    require(kind in ("synthesize_m0", "revise_model", "repair_model", "extract_ratings", "direct_zero_shot", "direct_with_history"),
            f"unknown MSA prompt kind: {kind}")
    body = copy.deepcopy(payload)
    body["instruction"] = prompts[kind]["instruction"]
    if kind == "synthesize_m0":
        body["json_contract"] = prompts["synthesize_m0"]["json_contract"]
    return [
        {"role": "system", "content": prompts["system_common"]},
        {"role": "user", "content": json.dumps(body, indent=2, sort_keys=True, allow_nan=False)},
    ]


def parse_msa_ratings(text, network):
    require(type(text) is str and len(text.encode()) <= 65536, "MSA rating response invalid or too large")
    obj = loads(text)
    obs_domains = {v.name: v.states for v in network.observed_schema}
    require(type(obj) is dict and set(obj) == set(obs_domains), "MSA rating keys must match authored observed_schema")
    for k, v in obj.items():
        require(type(v) is str and v in obs_domains[k], f"{k}: invalid authored state {v!r}")
    return obj


class MockMsaProvider:
    """Deterministic offline MSA provider for zero-network unit testing."""

    name = "trusted-local-msa-mock"
    version = "msa-mock/1"

    def __init__(self, *, fail_first_revision=False):
        self.fail_first_revision = fail_first_revision
        self._failed_rev = set()
        self.calls = 0

    def _base_spec(self, shift=0.0, revision_note="", add_hidden=False):
        def clamp(x):
            return round(min(0.95, max(0.05, x)), 4)

        schema = [
            {
                "name": "mechanism_direction",
                "question": "Does the proposed change target a real weakness in the parent?",
                "states": ["harmful", "uncertain", "helpful"],
                "state_definitions": {
                    "harmful": "Likely degrades log loss.",
                    "uncertain": "Plausible but unclear benefit.",
                    "helpful": "Strong, well-motivated improvement.",
                },
            },
            {
                "name": "overfit_risk",
                "question": "How likely is the change to overfit on Leaf Classification?",
                "states": ["low", "high"],
                "state_definitions": {
                    "low": "Well-regularized or low-variance edit.",
                    "high": "High variance or unregularized capacity jump.",
                },
            },
        ]
        nodes = [
            {"name": "mechanism_direction", "kind": "observed", "parents": [],
             "cpt": {"": {"harmful": 0.3, "uncertain": 0.4, "helpful": 0.3}}},
            {"name": "overfit_risk", "kind": "observed", "parents": [],
             "cpt": {"": {"low": 0.6, "high": 0.4}}},
        ]
        if add_hidden:
            nodes.append({
                "name": "h0", "kind": "hidden", "parents": [],
                "description": "Tree has remaining headroom above parent baseline.",
                "cpt": {"": {"false": clamp(0.4 - shift), "true": clamp(0.6 + shift)}},
            })
            cpt = {}
            for h in ("false", "true"):
                h_adj = 0.15 if h == "true" else -0.15
                for m, base in (("harmful", 0.15), ("uncertain", 0.40), ("helpful", 0.72)):
                    for o, o_adj in (("low", 0.08), ("high", -0.08)):
                        p = clamp(base + h_adj + o_adj + shift)
                        cpt[f"{h}|{m}|{o}"] = {"false": round(1 - p, 4), "true": p}
            nodes.append({"name": "improve", "kind": "target", "parents": ["h0", "mechanism_direction", "overfit_risk"], "cpt": cpt})
        else:
            cpt = {}
            for m, base in (("harmful", 0.15), ("uncertain", 0.42), ("helpful", 0.75)):
                for o, o_adj in (("low", 0.06), ("high", -0.06)):
                    p = clamp(base + o_adj + shift)
                    cpt[f"{m}|{o}"] = {"false": round(1 - p, 4), "true": p}
            nodes.append({"name": "improve", "kind": "target", "parents": ["mechanism_direction", "overfit_risk"], "cpt": cpt})
        obj = {"schema_version": 2, "task": "leaf", "observed_schema": schema, "nodes": nodes}
        if revision_note:
            obj["revision_note"] = revision_note
        return json.dumps(obj, sort_keys=True)

    def call_messages(self, messages, model_id):
        self.calls += 1
        user_obj = json.loads(messages[1]["content"])
        meta = {
            "served_model_id": None, "serving_provider": self.name, "generation_id": f"mock-{self.calls:04d}",
            "finish_reason": "stop", "http_status": 200, "transport_attempts": 1, "latency_ms": 1,
            "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0,
            "cost_usd": "0", "cost_reported": False,
            "messages_sha256": sha256(canonical(messages).encode()).hexdigest(),
        }
        if "json_contract" in user_obj:
            return self._base_spec(shift=0.0), meta
        if "validator_only_repair" in user_obj:
            return self._base_spec(shift=0.05, revision_note="Repaired syntax error.", add_hidden=True), meta
        if "previous_model" in user_obj:
            step = len(user_obj["observed_level1_history"])
            if self.fail_first_revision and (model_id, step) not in self._failed_rev and step == 1:
                self._failed_rev.add((model_id, step))
                return "{bad json", meta
            wins = sum(1 for item in user_obj["observed_level1_history"] if item["observed_outcome"]["improved"])
            shift = (wins / max(1, step) - 0.5) * 0.15
            return self._base_spec(shift=shift, revision_note=f"Updated after {step} obs ({wins} improved).", add_hidden=(step >= 2)), meta
        if "observed_schema" in user_obj:
            key = sha256((model_id + canonical(user_obj["blind_input"])).encode()).digest()
            return json.dumps({
                "mechanism_direction": ("harmful", "uncertain", "helpful")[key[0] % 3],
                "overfit_risk": ("low", "high")[key[1] % 2],
            }), meta
        key = sha256((model_id + canonical(user_obj["blind_input"]) + str(len(user_obj.get("observed_level1_history", [])))).encode()).digest()
        return json.dumps({"probability": round((1 + key[0] % 9) / 10, 2)}), meta

    def usage_summary(self):
        return {"requests_made": 0, "request_limit": 0, "budget_cap_usd": "0", "total_cost_usd": "0", "by_model": {}}


def _synthetic_level1_outcome(candidate_id, step_index):
    before = Fraction(60, 100)
    after = Fraction(55 if step_index % 2 == 1 else 64, 100)
    gain = before - after
    return {
        "candidate_id": candidate_id, "parent_log_loss": str(float(before)), "new_log_loss": str(float(after)),
        "gain_exact": str(gain), "gain": round(float(gain), 6), "improved": bool(gain > 0),
        "summary": "improved" if gain > 0 else "worsened_or_tied",
    }


def run_msa(root, prepared, out_dir, provider, *, mode="mock", split="development", vendor=None, level2_limit=None, resume=False):
    """Run Study 2 sequential MSA (M_0 -> observe L1_1 -> M_1 ... -> M_4 -> predict L2)."""
    root, prepared, out_dir = Path(root), Path(prepared), Path(out_dir)
    if resume:
        require(out_dir.is_dir(), "resume requires an existing run directory")
        require(not (out_dir / "run_manifest.json").exists(), "run is already complete (run_manifest.json exists)")
    else:
        require(not out_dir.exists(), "MSA run output already exists")
    require(mode in ("mock", "live"), "mode must be mock or live")
    require(split in ("development", "holdout"), "split must be development or holdout")
    if mode == "mock":
        require(split == "development", "mock MSA runs are restricted to development split")
        require(provider.name == "trusted-local-msa-mock", "mock mode requires MockMsaProvider")
    else:
        require(vendor is not None, "live MSA runs require vendor path for causal Level-1 outcome observation")
        require(provider.name != "trusted-local-msa-mock", "live mode requires a live provider")
    if split == "holdout":
        require(level2_limit is None, "holdout MSA runs must evaluate all Level-2 candidates; partial limit forbidden")

    config = read_json(root / "config/models.json")
    protocol = read_json(root / "config/msa_leaf_protocol.json")
    prompts = read_json(root / "config/msa_prompts_v1.json")
    if mode == "live":
        require(config.get("network_execution_enabled") is True and config.get("paid_calls_authorized") is True,
                "live execution is not authorized in config/models.json")
        require(all(m.get("enabled") is True for m in config["models"]), "all four models must be enabled")
    else:
        require(config.get("network_execution_enabled") is False and config.get("paid_calls_authorized") is False,
                "config/models.json must remain disabled for mock MSA runs")

    prepared_manifest, available, roots = load_msa_prepared(prepared, split)
    model_ids = [m["model_id"] for m in config["models"]]
    require(len(model_ids) == len(set(model_ids)) == 4, "expected four distinct configured models")

    by_tree = defaultdict(lambda: {1: [], 2: []})
    for row in available:
        by_tree[row["tree_id"]][row["level"]].append(row)
    selected_trees = sorted(by_tree.keys())
    for tid in selected_trees:
        by_tree[tid][1].sort(key=lambda r: r["candidate_id"])
        by_tree[tid][2].sort(key=lambda r: r["candidate_id"])
        if split == "development" and level2_limit is not None:
            require(type(level2_limit) is int and 0 <= level2_limit <= len(by_tree[tid][2]), "invalid level2_limit")
            by_tree[tid][2] = by_tree[tid][2][:level2_limit]

    selected_ids = [r["candidate_id"] for tid in selected_trees for lvl in (1, 2) for r in by_tree[tid][lvl]]
    frozen_sources = {name: checksum(root / name) for name in MSA_SOURCES}
    common = {
        "fixture_only": (mode == "mock"),
        "protocol_sha256": frozen_sources["config/msa_leaf_protocol.json"],
        "evaluator_sha256": frozen_sources["src/msa_bn.py"],
    }

    ratings_path = out_dir / "ratings.jsonl"
    preds_path = out_dir / "predictions.jsonl"
    requests_path = out_dir / "requests.jsonl"
    existing_preds = {}
    if resume:
        require(preds_path.is_file() and ratings_path.is_file(), "resume directory missing predictions.jsonl or ratings.jsonl")
        for row in read_jsonl(preds_path):
            existing_preds[(row["model_id"], row["candidate_id"])] = row
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
        ratings_path.open("x").close()
        preds_path.open("x").close()
        requests_path.open("x").close()

    requests = []
    synthesis_log = {m: {} for m in model_ids}
    observed_l1_log = {m: {} for m in model_ids}

    def load_existing_freeze(model_index, model_id, tree_id, stage, *, must_match_net=None):
        fname = f"model-{model_index:02d}-{tree_id}-{stage}.freeze.json"
        fpath = out_dir / fname
        if not fpath.is_file():
            return None, None, None
        item = read_json(fpath)
        rec = item["receipt"]
        bindings = rec["bindings"]
        require(bindings["model_id"] == model_id and bindings["tree_id"] == tree_id and bindings["stage"] == stage,
                f"resume freeze binding mismatch in {fname}")
        require(bindings["protocol_sha256"] == common["protocol_sha256"] and bindings["evaluator_sha256"] == common["evaluator_sha256"],
                f"protocol or evaluator changed since {fname} was frozen")
        verified = verify_frozen_msa(item["text"], rec, bindings, expected_task="leaf")
        if must_match_net is not None:
            check_observed_schema_preserved(must_match_net, verified)
        info = {
            "status": "ok", "attempts": bindings["attempt"], "file": fname,
            "spec_sha256": verified.spec_sha256, "model_version": bindings["model_version"], "provider": bindings["provider"],
            "implied_prior": rec["implied_prior_p_improve_exact"],
            "hidden_nodes": rec["hidden_nodes"], "edges": rec["edges"],
            "revision_note": rec["revision_note"], "diagnostics": rec["diagnostics"],
            "resumed": True,
        }
        return verified, item["text"], info

    def call(kind, model_id, payload, *, tree_id, candidate_id=None, stage=None):
        messages = render_msa_messages(kind, payload, prompts)
        req = {
            "request_id": f"msa-{len(requests)+1:04d}", "kind": kind, "model_id": model_id,
            "tree_id": tree_id, "candidate_id": candidate_id, "stage": stage, "mode": mode, "split": split,
            "history": [], "messages_sha256": sha256(canonical(messages).encode()).hexdigest(),
        }
        try:
            content, meta = provider.call_messages(messages, model_id)
            req.update({
                "served_model_id": meta.get("served_model_id"),
                "serving_provider": meta.get("serving_provider"),
                "generation_id": meta.get("generation_id"),
                "finish_reason": meta.get("finish_reason"),
                "http_status": meta.get("http_status"),
                "transport_attempts": meta.get("transport_attempts"),
                "latency_ms": meta.get("latency_ms"),
                "prompt_tokens": meta.get("prompt_tokens"),
                "completion_tokens": meta.get("completion_tokens"),
                "reasoning_tokens": meta.get("reasoning_tokens"),
                "total_tokens": meta.get("total_tokens"),
                "cost_usd": meta.get("cost_usd"),
                "response_sha256": sha256(content.encode()).hexdigest(),
                "status": "returned",
            })
            return content, meta
        except Exception as exc:
            req["status"] = "provider_failed"
            req["error_type"] = type(exc).__name__
            req["error_detail"] = str(exc)[:240]
            raise
        finally:
            requests.append(req)
            with requests_path.open("a") as stream:
                stream.write(canonical(req) + "\n")

    def synthesize_or_revise(model_index, model_id, tree_id, stage, base_kind, base_payload, *, must_match_net=None):
        previous_error = None
        previous_text = ""
        for attempt in (1, 2):
            kind = base_kind if attempt == 1 else "repair_model"
            payload = copy.deepcopy(base_payload)
            if previous_error is not None:
                payload["validator_only_repair"] = {
                    "error": previous_error, "previous_spec": previous_text,
                    "instruction": "Repair only this schema/normalization/coverage error.",
                }
            try:
                text, meta = call(kind, model_id, payload, tree_id=tree_id, stage=stage)
            except Exception as exc:
                return None, None, {"status": "failed", "reason": type(exc).__name__, "attempts": attempt}
            try:
                net = parse_msa_spec(text, expected_task="leaf")
                if must_match_net is not None:
                    check_observed_schema_preserved(must_match_net, net)
                served_ver = str(meta.get("served_model_id") or model_id)[:160]
                served_prov = str(meta.get("serving_provider") or provider.name)[:160]
                bindings = {
                    **common, "model_id": model_id, "model_version": served_ver, "provider": served_prov,
                    "tree_id": tree_id, "stage": stage, "attempt": attempt,
                    "source_sha256": sha256(text.encode()).hexdigest(),
                }
                receipt = freeze_msa_program(text, bindings, expected_task="leaf")
                verified = verify_frozen_msa(text, receipt, bindings, expected_task="leaf")
                fname = f"model-{model_index:02d}-{tree_id}-{stage}.freeze.json"
                write_json(out_dir / fname, {"text": text, "receipt": receipt})
                info = {
                    "status": "ok", "attempts": attempt, "file": fname,
                    "spec_sha256": verified.spec_sha256, "model_version": served_ver, "provider": served_prov,
                    "implied_prior": receipt["implied_prior_p_improve_exact"],
                    "hidden_nodes": receipt["hidden_nodes"], "edges": receipt["edges"],
                    "revision_note": receipt["revision_note"], "diagnostics": receipt["diagnostics"],
                }
                return verified, text, info
            except (MsaSpecError, ValueError, TypeError) as exc:
                previous_text = (text if type(text) is str else "[nonserializable]")[:65536]
                previous_error = {"code": "invalid_msa_bn_spec", "validator_detail": str(exc)[:300]}
        return None, None, {"status": "failed", "reason": previous_error["code"] if previous_error else "unknown", "attempts": 2}

    def predict_candidate(model_id, tree_id, cand, *, step_label, history, m0_net, current_net, active_stage):
        payload = copy.deepcopy(cand["payload"])
        row = {
            "model_id": model_id, "tree_id": tree_id, "candidate_id": cand["candidate_id"],
            "level": cand["level"], "step": step_label, "active_b2_stage": active_stage,
            "mode": mode, "split": split, "ratings": None,
            "blind_payload_sha256": sha256(canonical(payload).encode()).hexdigest(),
            "arms": {},
        }
        # Arm A1: zero-shot direct
        try:
            d1_text, _ = call("direct_zero_shot", model_id, {"blind_input": payload},
                              tree_id=tree_id, candidate_id=cand["candidate_id"], stage=f"{step_label}_A1")
            row["arms"]["A1"] = {"status": "ok", "p_exact": parse_direct(d1_text)}
        except Exception as exc:
            row["arms"]["A1"] = {"status": "failed", "reason": f"A1_failed:{type(exc).__name__}"}

        # Arm A2: direct with observed Level-1 history (copies A1 when history is empty)
        if not history:
            row["arms"]["A2"] = copy.deepcopy(row["arms"]["A1"])
            row["arms"]["A2"]["copied_from_A1_empty_history"] = True
        else:
            try:
                hist_for_a2 = [
                    {
                        "step": h["step"], "proposal_title": h["proposal_title"],
                        "proposal_idea": h["proposal_idea"], "observed_outcome": h["observed_outcome"],
                    }
                    for h in history
                ]
                d2_text, _ = call("direct_with_history", model_id,
                                  {"blind_input": payload, "observed_level1_history": hist_for_a2},
                                  tree_id=tree_id, candidate_id=cand["candidate_id"], stage=f"{step_label}_A2")
                row["arms"]["A2"] = {"status": "ok", "p_exact": parse_direct(d2_text)}
            except Exception as exc:
                row["arms"]["A2"] = {"status": "failed", "reason": f"A2_failed:{type(exc).__name__}"}

        # Extract authored observed-variable ratings & run B1 (M_0) and B2 (current M_t)
        if m0_net is None:
            row["arms"]["B1"] = {"status": "failed", "reason": "m0_synthesis_failed"}
            row["arms"]["B2"] = {"status": "failed", "reason": "m0_synthesis_failed"}
        else:
            try:
                r_text, _ = call("extract_ratings", model_id,
                                 {"blind_input": payload, "observed_schema": m0_net.rubric_dict()},
                                 tree_id=tree_id, candidate_id=cand["candidate_id"], stage=f"{step_label}_ratings")
                ratings = parse_msa_ratings(r_text, m0_net)
                row["ratings"] = ratings
                row["ratings_sha256"] = sha256(canonical(ratings).encode()).hexdigest()
                with ratings_path.open("a") as stream:
                    stream.write(canonical({
                        "model_id": model_id, "tree_id": tree_id, "candidate_id": cand["candidate_id"],
                        "level": cand["level"], "ratings": ratings, "ratings_sha256": row["ratings_sha256"],
                    }) + "\n")
                b1_res = infer_msa(m0_net, ratings, include_assignments=True)
                row["arms"]["B1"] = {"status": "ok", "p_exact": b1_res["probability_exact"], "trace": b1_res}
                b2_res = infer_msa(current_net, ratings, include_assignments=True)
                row["arms"]["B2"] = {"status": "ok", "p_exact": b2_res["probability_exact"], "trace": b2_res}
            except Exception as exc:
                row["arms"]["B1"] = {"status": "failed", "reason": f"ratings_failed:{type(exc).__name__}"}
                row["arms"]["B2"] = {"status": "failed", "reason": f"ratings_failed:{type(exc).__name__}"}

        with preds_path.open("a") as stream:
            stream.write(canonical(row) + "\n")
        return row

    for model_index, model_id in enumerate(model_ids):
        persisted_for_model = {cid for (m, cid) in existing_preds if m == model_id}
        for tree_id in selected_trees:
            root_info = roots[tree_id]
            m0_net, m0_text, m0_info = (load_existing_freeze(model_index, model_id, tree_id, "m0") if resume else (None, None, None))
            if m0_net is None:
                m0_net, m0_text, m0_info = synthesize_or_revise(
                    model_index, model_id, tree_id, "m0", "synthesize_m0",
                    {"task": "leaf", "task_description": root_info["task_description"],
                     "event": root_info["event"], "root_train_py": root_info["root_train_py"]},
                )
            tree_stages = {"m0": m0_info}
            current_net, current_text, active_stage = m0_net, m0_text, "m0"
            history = []
            observed_records = []

            # Sequential Level-1 loop: predict t -> persist -> observe t -> revise M_{t-1} -> M_t
            for step_idx, cand in enumerate(by_tree[tree_id][1], start=1):
                existing = existing_preds.get((model_id, cand["candidate_id"]))
                if existing is not None:
                    row = existing
                else:
                    row = predict_candidate(
                        model_id, tree_id, cand, step_label=f"L1_{step_idx}",
                        history=history, m0_net=m0_net, current_net=current_net, active_stage=active_stage,
                    )
                persisted_for_model.add(cand["candidate_id"])

                # Strictly causal single-row Level-1 observation AFTER prediction persistence.
                if mode == "mock":
                    obs = _synthetic_level1_outcome(cand["candidate_id"], step_idx)
                else:
                    obs = load_single_level1_outcome(vendor, prepared, split, cand["candidate_id"], persisted_for_model)
                observed_records.append({"step": step_idx, **obs})
                history.append({
                    "step": step_idx,
                    "candidate_id": cand["candidate_id"],
                    "proposal_title": cand["payload"]["proposal"]["title"],
                    "proposal_idea": cand["payload"]["proposal"]["idea"],
                    "extracted_ratings": row["ratings"],
                    "b2_predicted_p_improve": (
                        round(float(Fraction(row["arms"]["B2"]["p_exact"])), 4)
                        if row["arms"]["B2"]["status"] == "ok" else None
                    ),
                    "observed_outcome": {
                        "gain": obs["gain"],
                        "improved": obs["improved"],
                        "summary": obs["summary"],
                    },
                })

                # Revise M_{t-1} -> M_t if we have a valid initial schema.
                if m0_net is not None:
                    stage = f"m{step_idx}"
                    rev_net, rev_text, rev_info = (
                        load_existing_freeze(model_index, model_id, tree_id, stage, must_match_net=m0_net)
                        if resume else (None, None, None)
                    )
                    if rev_net is None:
                        rev_net, rev_text, rev_info = synthesize_or_revise(
                            model_index, model_id, tree_id, stage, "revise_model",
                            {
                                "task": "leaf",
                                "task_description": root_info["task_description"],
                                "event": root_info["event"],
                                "previous_stage": active_stage,
                                "previous_model": json.loads(current_text),
                                "observed_level1_history": history,
                            },
                            must_match_net=m0_net,
                        )
                    if rev_net is not None:
                        current_net, current_text, active_stage = rev_net, rev_text, stage
                        tree_stages[stage] = rev_info
                    else:
                        tree_stages[stage] = {**rev_info, "status": "failed_kept_previous", "kept_stage": active_stage}

            # Evaluate ALL Level-2 candidates blindly using frozen final revised model (M_4) & static M_0.
            for l2_idx, cand in enumerate(by_tree[tree_id][2], start=1):
                if (model_id, cand["candidate_id"]) not in existing_preds:
                    predict_candidate(
                        model_id, tree_id, cand, step_label=f"L2_{l2_idx}",
                        history=history, m0_net=m0_net, current_net=current_net, active_stage=active_stage,
                    )
                persisted_for_model.add(cand["candidate_id"])

            synthesis_log[model_id][tree_id] = tree_stages
            observed_l1_log[model_id][tree_id] = observed_records

    if not requests_path.exists():
        requests_path.open("x").close()
    usage = provider.usage_summary()
    manifest = {
        "version": MSA_RUN_VERSION, "study": "study2_msa_leaf", "mode": mode, "split": split,
        "resumed_from_checkpoint": bool(resume),
        "scientific_results": (mode == "live"),
        "api_calls": usage["requests_made"], "provider_calls": len(requests),
        "model_ids": model_ids, "tree_ids": selected_trees, "candidate_ids": selected_ids,
        "provider": provider.name, "client_version": provider.version,
        "synthesis": synthesis_log, "observed_level1_outcomes": observed_l1_log,
        "usage_summary": usage,
        "holdout_complete_pool": (split == "holdout" and len(selected_ids) == len(available)),
        "level2_outcomes_read": False,
        "source_sha256": frozen_sources,
        "prepared_manifest_sha256": checksum(prepared / "manifest.json"),
        f"{split}_inputs_sha256": prepared_manifest["files_sha256"][f"{split}.inputs.jsonl"],
        f"{split}_roots_sha256": prepared_manifest["files_sha256"][f"{split}.roots.json"],
        "artifacts_sha256": {p.name: checksum(p) for p in out_dir.iterdir() if p.is_file()},
    }
    write_json(out_dir / "run_manifest.json", manifest)
    return manifest


def verify_msa_run(run_dir, *, root=None):
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / "run_manifest.json")
    require(manifest["version"] == MSA_RUN_VERSION and manifest["mode"] in ("mock", "live"), "unsupported MSA run")
    if manifest["mode"] == "live":
        require(type(manifest.get("api_calls")) is int and manifest["api_calls"] > 0, "live MSA run recorded zero API calls")
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    require(set(manifest["source_sha256"]) == set(MSA_SOURCES), "invalid MSA source inventory")
    for name in MSA_SOURCES:
        require(checksum(root / name) == manifest["source_sha256"][name], f"MSA trusted source changed: {name}")
    require(manifest["model_ids"] == [m["model_id"] for m in read_json(root / "config/models.json")["models"]], "configured models changed")

    expected_files = {"requests.jsonl", "ratings.jsonl", "predictions.jsonl"}
    for model_id in manifest["model_ids"]:
        for tree_id, stages in manifest["synthesis"][model_id].items():
            for st_info in stages.values():
                if st_info.get("status") == "ok":
                    expected_files.add(st_info["file"])
    require(set(manifest["artifacts_sha256"]) == expected_files, "missing or unexpected MSA frozen artifacts")
    for fname, digest in manifest["artifacts_sha256"].items():
        require(type(fname) is str and Path(fname).name == fname, "unsafe artifact path")
        require(checksum(run_dir / fname) == digest, f"MSA artifact drift: {fname}")

    common = {
        "fixture_only": (manifest["mode"] == "mock"),
        "protocol_sha256": manifest["source_sha256"]["config/msa_leaf_protocol.json"],
        "evaluator_sha256": manifest["source_sha256"]["src/msa_bn.py"],
    }
    for model_id in manifest["model_ids"]:
        for tree_id, stages in manifest["synthesis"][model_id].items():
            m0_net = None
            for stage, st_info in stages.items():
                if st_info.get("status") == "ok":
                    item = read_json(run_dir / st_info["file"])
                    bindings = {
                        **common, "model_id": model_id, "model_version": st_info["model_version"],
                        "provider": st_info["provider"], "tree_id": tree_id, "stage": stage,
                        "attempt": st_info["attempts"], "source_sha256": sha256(item["text"].encode()).hexdigest(),
                    }
                    net = verify_frozen_msa(item["text"], item["receipt"], bindings, expected_task="leaf")
                    require(net.spec_sha256 == st_info["spec_sha256"], "frozen MSA spec mismatch")
                    if stage == "m0":
                        m0_net = net
                    elif m0_net is not None:
                        check_observed_schema_preserved(m0_net, net)

    preds = read_jsonl(run_dir / "predictions.jsonl")
    seen = set()
    for row in preds:
        pair = (row["model_id"], row["candidate_id"])
        require(pair not in seen, "duplicate MSA prediction row")
        seen.add(pair)
        require(set(row["arms"]) == set(MSA_ARMS), "missing arm in MSA prediction row")
        for arm in MSA_ARMS:
            st = row["arms"][arm].get("status")
            require(st in ("ok", "failed"), "invalid MSA arm status")
            if st == "failed":
                require("p_exact" not in row["arms"][arm], "failed arm cannot carry substitute p_exact")
    expected_pairs = {(m, c) for m in manifest["model_ids"] for c in manifest["candidate_ids"]}
    require(seen == expected_pairs, "incomplete MSA prediction grid")
    return manifest


def synthetic_msa_outcomes(run_dir, out_path, *, root=None):
    manifest = verify_msa_run(run_dir, root=root)
    rows = []
    for i, cid in enumerate(manifest["candidate_ids"]):
        rows.append({
            "candidate_id": cid, "parent_log_loss": "0.60",
            "new_log_loss": ("0.54", "0.60", "0.66")[i % 3],
            "prompted_direction": "improve" if i % 2 == 0 else "worsen",
        })
    write_json(out_path, {"provenance": "synthetic_fixture_never_real_benchmark", "split": manifest["split"], "rows": rows})
    return len(rows)


def _msa_pool_metrics(rows, outcomes, ids, arm):
    if not ids:
        return None
    probs = {k: Fraction(rows[k]["arms"][arm]["p_exact"]) for k in ids}
    gains = {k: outcomes[k]["gain"] for k in ids}
    brier = sum((probs[k] - int(gains[k] > 0)) ** 2 for k in ids) / len(ids)
    return {"n": len(ids), "brier": shown(brier), "selection": tie_averaged_top_k(probs, gains)}


def score_msa_run(run_dir, outcomes_path, out_path, *, root=None):
    manifest = verify_msa_run(run_dir, root=root)
    outcomes_doc = read_json(outcomes_path)
    require(outcomes_doc["split"] == manifest["split"], "outcome split mismatch")
    if manifest["mode"] == "live":
        expected_prov = "real_holdout_outcomes_evaluation_only" if manifest["split"] == "holdout" else "real_development_outcomes_evaluation_only"
        require(outcomes_doc["provenance"] == expected_prov, "live MSA scoring requires matching real evaluation-only outcomes")
        if manifest["split"] == "holdout":
            require(outcomes_doc.get("complete_holdout_pool") is True, "holdout outcomes must come from complete-pool gate")
            require(outcomes_doc.get("run_manifest_sha256") == checksum(Path(run_dir) / "run_manifest.json"), "outcomes bound to different run")
        scientific = True
    else:
        require(outcomes_doc["provenance"] in ("synthetic_fixture_never_real_benchmark", "real_development_outcomes_evaluation_only"), "invalid provenance")
        scientific = False

    outcomes = {}
    for row in outcomes_doc["rows"]:
        require(set(row) == {"candidate_id", "parent_log_loss", "new_log_loss", "prompted_direction"}, "unexpected outcome keys")
        k = row["candidate_id"]
        require(k not in outcomes and k in manifest["candidate_ids"], "duplicate or out-of-pool outcome")
        before, after = number(row["parent_log_loss"]), number(row["new_log_loss"])
        outcomes[k] = {"gain": before - after, "direction": row["prompted_direction"]}
    require(set(outcomes) == set(manifest["candidate_ids"]), "missing outcomes")

    preds = read_jsonl(Path(run_dir) / "predictions.jsonl")
    grouped = {m: {} for m in manifest["model_ids"]}
    for row in preds:
        grouped[row["model_id"]][row["candidate_id"]] = row

    l1_ids = {c for c in manifest["candidate_ids"] if next(iter(grouped.values()))[c]["level"] == 1}
    l2_ids = {c for c in manifest["candidate_ids"] if next(iter(grouped.values()))[c]["level"] == 2}
    imp_l2_ids = {c for c in l2_ids if outcomes[c]["direction"] == "improve"}

    matched_l2 = {m: {c for c in l2_ids if all(grouped[m][c]["arms"][a]["status"] == "ok" for a in MSA_ARMS)} for m in manifest["model_ids"]}
    common_l2 = set.intersection(*matched_l2.values()) if matched_l2 else set()
    matched_all = {m: {c for c in manifest["candidate_ids"] if all(grouped[m][c]["arms"][a]["status"] == "ok" for a in MSA_ARMS)} for m in manifest["model_ids"]}
    common_all = set.intersection(*matched_all.values()) if matched_all else set()

    result = {
        "mode": manifest["mode"], "split": manifest["split"], "scientific_results": scientific,
        "outcomes_provenance": outcomes_doc["provenance"],
        "pool_counts": {"all": len(manifest["candidate_ids"]), "level_1": len(l1_ids), "level_2": len(l2_ids), "common_level_2": len(common_l2), "common_all": len(common_all)},
        "run_manifest_sha256": checksum(Path(run_dir) / "run_manifest.json"),
        "outcomes_sha256": checksum(outcomes_path),
        "models": {},
    }
    for m in manifest["model_ids"]:
        rows = grouped[m]
        # Track per-variable state usage across all rated candidates (collapse diagnostic!).
        var_usage = defaultdict(Counter)
        for row in rows.values():
            if row.get("ratings"):
                for vk, vv in row["ratings"].items():
                    var_usage[vk][vv] += 1
        m_l1 = {c for c in l1_ids if all(rows[c]["arms"][a]["status"] == "ok" for a in MSA_ARMS)}
        m_res = {
            "matched_level_2_n": len(matched_l2[m]),
            "matched_level_1_n": len(m_l1),
            "matched_all_n": len(matched_all[m]),
            "variable_state_usage": {vk: dict(vc) for vk, vc in sorted(var_usage.items())},
            "level_2_primary": {},
            "level_1_sequential": {},
            "all_candidates": {},
            "improve_direction_level_2": {"eligible_n": len(imp_l2_ids), "arms": {}},
        }
        for arm in MSA_ARMS:
            valid_l2 = {c for c in l2_ids if rows[c]["arms"][arm]["status"] == "ok"}
            m_res["level_2_primary"][arm] = {
                "valid_n": len(valid_l2), "failed_n": len(l2_ids) - len(valid_l2),
                "own_valid_pool": _msa_pool_metrics(rows, outcomes, valid_l2, arm),
                "matched_all_arms_pool": _msa_pool_metrics(rows, outcomes, matched_l2[m], arm),
                "common_all_models_pool": _msa_pool_metrics(rows, outcomes, common_l2, arm),
            }
            m_res["level_1_sequential"][arm] = _msa_pool_metrics(rows, outcomes, m_l1, arm)
            m_res["all_candidates"][arm] = {
                "matched_all_arms_pool": _msa_pool_metrics(rows, outcomes, matched_all[m], arm),
                "common_all_models_pool": _msa_pool_metrics(rows, outcomes, common_all, arm),
            }
            m_res["improve_direction_level_2"]["arms"][arm] = _msa_pool_metrics(rows, outcomes, matched_l2[m] & imp_l2_ids, arm)
        result["models"][m] = m_res

    write_json(out_path, result)
    return result
