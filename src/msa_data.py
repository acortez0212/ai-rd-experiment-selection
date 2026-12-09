"""Blind preparation for Study 2 (leaf) and strict causal Level-1 observation / Level-2 holdout gating."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import re
import secrets

from spooky_data import (DataError, META, TEXT, canonical, checksum, mask_scores,
                         project_object, read_json, read_jsonl, require, sanitize,
                         write_json, write_jsonl)

MSA_DATA_VERSION = "msa-leaf-inputs/1"
LEAF_TREES = ("leaf-fable", "leaf-gpt", "leaf-kimi")
LEAF_TASK = "Classify botanical leaf specimens into 99 species from pre-extracted shape, margin, and texture features (plus optional leaf images). Evaluate the candidate relative to the supplied immediate-parent method."
LEAF_EVENT = "The candidate has strictly lower multi-class log loss than its actual immediate parent; a tie is not improvement."


def _load_leaf_metadata(source, expected_sha256):
    require(checksum(source) == expected_sha256, "source checksum differs from pinned release")
    rows = []
    with Path(source).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            task = project_object(line, {"task_short"})
            if task.get("task_short") == "leaf":
                rows.append(project_object(line, META | TEXT))
    require(checksum(source) == expected_sha256, "source changed during preparation")
    require(bool(rows), "no leaf records")
    return rows


def _validate_leaf_joins(rows):
    by_node, ids = {}, set()
    for row in rows:
        require(set(row) == META | TEXT, "missing or unexpected projected fields")
        require(row["tree"] in LEAF_TREES and row["task_short"] == "leaf", "unexpected task/tree")
        require(row["metric"] == "multi-class log loss" and row["lower_is_better"] is True, "unexpected score direction")
        require(type(row["level"]) is int and row["level"] in (1, 2), "unexpected depth")
        require(type(row["node"]) is str and re.fullmatch("[a-f0-9]{8,64}", row["node"]), "invalid node identifier")
        require(row["parent_node"] == "root" or (type(row["parent_node"]) is str and re.fullmatch("[a-f0-9]{8,64}", row["parent_node"])), "invalid parent identifier")
        require(row["id"] == f"{row['tree']}/{row['parent_node']}->{row['node']}", "inconsistent source ID")
        key = (row["tree"], row["node"])
        require(key not in by_node and row["id"] not in ids, "duplicate candidate or node")
        by_node[key] = row
        ids.add(row["id"])
        require(all(type(row[k]) is str and row[k].strip() for k in ("writer", "title", "idea")), "empty text or identity")
    joined = 0
    for row in rows:
        if row["parent_node"] == "root":
            require(row["level"] == 1, "nonroot depth with root parent")
        else:
            parent = by_node.get((row["tree"], row["parent_node"]))
            require(parent is not None and row["level"] == parent["level"] + 1, "missing or wrong-depth immediate parent")
            joined += 1
    return joined


def validate_msa_blind(record):
    require(type(record) is dict and set(record) == {"candidate_id", "tree_id", "level", "payload"}, "unexpected MSA blind record keys")
    require(re.fullmatch("c_[a-f0-9]{20}", record["candidate_id"]) is not None, "nonopaque candidate ID")
    require(re.fullmatch("t_[a-f0-9]{12}", record["tree_id"]) is not None, "nonopaque tree ID")
    require(type(record["level"]) is int and record["level"] in (1, 2), "invalid candidate level")
    payload = record["payload"]
    require(type(payload) is dict and set(payload) == {"task", "task_description", "event", "proposal", "parent_context"}, "unexpected payload keys")
    require(payload["task"] == "leaf" and payload["task_description"] == LEAF_TASK and payload["event"] == LEAF_EVENT, "wrong task/event")
    require(type(payload["proposal"]) is dict and set(payload["proposal"]) == {"title", "idea"}, "unexpected proposal keys")
    require(type(payload["parent_context"]) is dict and set(payload["parent_context"]) == {"format", "text"}, "unexpected parent context keys")
    require(payload["parent_context"]["format"] == "inert_immediate_parent_training_source", "invalid parent context format")
    from spooky_data import SCORE_MENTION
    for text in (*payload["proposal"].values(), payload["parent_context"]["text"]):
        require(type(text) is str and bool(text.strip()), "empty blind evidence")
        _, _, flags = sanitize(text, ())
        require(not flags, "possible leakage in blind text")
        require(SCORE_MENTION.search(text) is None, "unmasked score in blind text")


def prepare_leaf(vendor, out_dir, expected_sha256, *, salt=None):
    """Prepare blind leaf inputs and sanitized per-tree root code; zero outcomes decoded."""
    vendor, out_dir = Path(vendor).resolve(), Path(out_dir)
    require(not out_dir.exists(), "prepared output already exists")
    source = vendor / "data/ideas.jsonl"
    require(source.resolve().is_relative_to(vendor), "source escapes vendor")
    rows = _load_leaf_metadata(source, expected_sha256)
    joined = _validate_leaf_joins(rows)
    require({r["tree"] for r in rows} == set(LEAF_TREES), "release must contain all three leaf trees")
    salt = salt or secrets.token_hex(16)
    identities = [v for row in rows for v in (row["id"], row["tree"], row["node"], row["writer"])]
    opaque_cand = {r["id"]: "c_" + sha256((salt + "\0cand\0" + r["id"]).encode()).hexdigest()[:20] for r in rows}
    opaque_tree = {t: "t_" + sha256((salt + "\0tree\0" + t).encode()).hexdigest()[:12] for t in LEAF_TREES}
    require(len(set(opaque_cand.values())) == len(rows), "opaque candidate ID collision")
    require(len(set(opaque_tree.values())) == len(LEAF_TREES), "opaque tree ID collision")

    duplicates = defaultdict(list)
    for row in rows:
        duplicates[" ".join(row["idea"].casefold().split())].append(row)
    cross_split_dups = {
        r["id"] for group in duplicates.values()
        if any(r["tree"] == "leaf-fable" for r in group) and any(r["tree"] != "leaf-fable" for r in group)
        for r in group
    }

    # Sanitize root/train.py per tree (split-separated so dev cannot read holdout roots).
    roots_by_split = {"development": {}, "holdout": {}}
    parent_hashes = {}
    for tree in LEAF_TREES:
        split = "development" if tree == "leaf-fable" else "holdout"
        root_path = vendor / "data/code" / tree / "root/train.py"
        require(root_path.is_file() and root_path.resolve().is_relative_to(vendor), f"missing root train.py for {tree}")
        root_bytes = root_path.read_bytes()
        parent_hashes[f"{tree}/root"] = sha256(root_bytes).hexdigest()
        root_clean, _, root_flags = sanitize(root_bytes.decode("utf-8"), identities)
        root_clean, _ = mask_scores(root_clean)
        require(not root_flags, f"root train.py leakage flag for {tree}: {root_flags}")
        roots_by_split[split][opaque_tree[tree]] = {
            "tree_id": opaque_tree[tree],
            "task": "leaf",
            "task_description": LEAF_TASK,
            "event": LEAF_EVENT,
            "root_train_py": root_clean,
        }

    inputs = {"development": [], "holdout": []}
    mapping, reports = [], []
    for row in sorted(rows, key=lambda r: r["id"]):
        split = "development" if row["tree"] == "leaf-fable" else "holdout"
        cid = opaque_cand[row["id"]]
        tid = opaque_tree[row["tree"]]
        flags = ["exact_duplicate_across_split"] if row["id"] in cross_split_dups else []
        parent_path = vendor / "data/code" / row["tree"] / row["parent_node"] / "train.py"
        parent_text = ""
        if not parent_path.is_file() or not parent_path.resolve().is_relative_to(vendor):
            flags.append("missing_or_unsafe_parent_source")
        else:
            require(parent_path.stat().st_size <= 200000, "parent source exceeds size bound")
            parent_bytes = parent_path.read_bytes()
            parent_text = parent_bytes.decode("utf-8")
            if not parent_text.strip():
                flags.append("empty_parent_source")
            parent_hashes[f"{row['tree']}/{row['parent_node']}"] = sha256(parent_bytes).hexdigest()
        clean, replacements, score_replacements = {}, 0, 0
        for key, text in (("title", row["title"]), ("idea", row["idea"]), ("parent", parent_text)):
            clean[key], count, findings = sanitize(text, identities)
            clean[key], scores = mask_scores(clean[key])
            replacements += count
            score_replacements += scores
            flags.extend(findings)
        mapping.append({
            k: row[k] for k in ("id", "tree", "node", "parent_node", "level")
        } | {"candidate_id": cid, "tree_id": tid, "split": split, "eligible": not flags})
        reports.append({
            "candidate_id": cid, "tree_id": tid, "level": row["level"], "split": split,
            "identity_replacements": replacements, "score_replacements": score_replacements,
            "quarantined": bool(flags), "reason_codes": sorted(set(flags)),
        })
        if not flags:
            blind = {
                "candidate_id": cid, "tree_id": tid, "level": row["level"],
                "payload": {
                    "task": "leaf", "task_description": LEAF_TASK, "event": LEAF_EVENT,
                    "proposal": {"title": clean["title"], "idea": clean["idea"]},
                    "parent_context": {"format": "inert_immediate_parent_training_source", "text": clean["parent"]},
                },
            }
            validate_msa_blind(blind)
            inputs[split].append(blind)

    require(bool(inputs["development"]) and bool(inputs["holdout"]), "empty split after preparation")
    out_dir.mkdir(parents=True, exist_ok=False)
    for split, records in inputs.items():
        write_jsonl(out_dir / f"{split}.inputs.jsonl", records)
        write_json(out_dir / f"{split}.roots.json", roots_by_split[split])
    write_json(out_dir / "private_index.json", {"salt": salt, "trees": opaque_tree, "records": mapping})
    write_json(out_dir / "leakage_report.json", {
        "version": MSA_DATA_VERSION, "labels_decoded": False, "rows": reports,
        "semantic_duplicate_review_complete": False, "text_scan_is_not_a_proof_of_blindness": True,
    })
    files = ("development.inputs.jsonl", "holdout.inputs.jsonl", "development.roots.json",
             "holdout.roots.json", "private_index.json", "leakage_report.json")
    manifest = {
        "version": MSA_DATA_VERSION, "task": "leaf", "source_sha256": expected_sha256,
        "development_trees": ["leaf-fable"], "holdout_trees": ["leaf-gpt", "leaf-kimi"],
        "raw_counts": dict(Counter(m["split"] for m in mapping)),
        "eligible_counts": {k: len(v) for k, v in inputs.items()},
        "depth2_immediate_parent_joins_verified": joined,
        "outcome_values_decoded": False,
        "parent_source_sha256": parent_hashes,
        "files_sha256": {name: checksum(out_dir / name) for name in files},
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def load_msa_prepared(prepared, split="development"):
    prepared = Path(prepared)
    manifest = read_json(prepared / "manifest.json")
    require(manifest["version"] == MSA_DATA_VERSION and manifest["task"] == "leaf", "unsupported MSA prepared manifest")
    require(split in ("development", "holdout"), "unknown split")
    inp_file = f"{split}.inputs.jsonl"
    root_file = f"{split}.roots.json"
    require(checksum(prepared / inp_file) == manifest["files_sha256"][inp_file], "blind input checksum mismatch")
    require(checksum(prepared / root_file) == manifest["files_sha256"][root_file], "tree roots checksum mismatch")
    rows = read_jsonl(prepared / inp_file)
    for row in rows:
        validate_msa_blind(row)
    require(len({r["candidate_id"] for r in rows}) == len(rows) == manifest["eligible_counts"][split], "duplicate IDs or count mismatch")
    roots = read_json(prepared / root_file)
    return manifest, rows, roots


def load_single_level1_outcome(vendor, prepared, split, candidate_id, persisted_prediction_ids):
    """Strict causal Level-1-only single-row outcome observer for sequential MSA.

    Physically refuses:
    - Any candidate whose predictions have not already been persisted.
    - Any Level-2 candidate (Level-2 outcomes remain 100% sealed until end-of-run gate).
    - Any candidate outside the requested split.
    Never decodes prompted_direction or any other row's scores.
    """
    require(candidate_id in persisted_prediction_ids, "causal violation: cannot observe outcome before candidate prediction is persisted")
    prepared = Path(prepared)
    manifest = read_json(prepared / "manifest.json")
    require(manifest["version"] == MSA_DATA_VERSION and manifest["task"] == "leaf", "invalid MSA manifest")
    require(checksum(prepared / "private_index.json") == manifest["files_sha256"]["private_index.json"], "private index changed")
    index = read_json(prepared / "private_index.json")["records"]
    rec = next((r for r in index if r["candidate_id"] == candidate_id), None)
    require(rec is not None, "unknown candidate_id")
    require(rec["split"] == split, "split mismatch during Level-1 observation")
    require(rec["level"] == 1, "causal violation: Level-2 outcomes cannot be observed during prediction")
    source = Path(vendor) / "data/ideas.jsonl"
    require(checksum(source) == manifest["source_sha256"], "source checksum changed")
    with source.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            ident = project_object(line, {"id"})
            if ident.get("id") != rec["id"]:
                continue
            row = project_object(line, {"id", "parent_score", "new_score"})
            before = Fraction(row["parent_score"])
            after = Fraction(row["new_score"])
            gain = before - after
            return {
                "candidate_id": candidate_id,
                "parent_log_loss": str(row["parent_score"]),
                "new_log_loss": str(row["new_score"]),
                "gain_exact": str(gain),
                "gain": round(float(gain), 6),
                "improved": bool(gain > 0),
                "summary": "improved" if gain > 0 else "worsened_or_tied",
            }
    raise DataError("Level-1 outcome row not found in source")


def export_msa_outcomes(vendor, prepared, run_manifest, out_path, *, expected_split, root=None):
    """Evaluation-only outcome export (policy 5B; complete-grid gate for holdout)."""
    from msa_runner import verify_msa_run
    run_dir = Path(run_manifest).parent
    run = verify_msa_run(run_dir, root=root)
    require(run["split"] == expected_split, f"run split {run['split']} does not match expected {expected_split}")
    if expected_split == "holdout":
        require(run["mode"] == "live" and run["api_calls"] > 0, "holdout outcome export requires a verified live MSA run")
        require(run.get("holdout_complete_pool") is True, "holdout MSA run is not marked as complete pool")
    prepared = Path(prepared)
    manifest, inputs, _ = load_msa_prepared(prepared, expected_split)
    require(run["prepared_manifest_sha256"] == checksum(prepared / "manifest.json"), "prepared manifest changed")
    expected_ids = {r["candidate_id"] for r in inputs}
    if expected_split == "holdout":
        require(set(run["candidate_ids"]) == expected_ids, "partial holdout reveal is forbidden")
    else:
        require(set(run["candidate_ids"]) <= expected_ids, "run contains non-development IDs")
    require(checksum(prepared / "private_index.json") == manifest["files_sha256"]["private_index.json"], "private index changed")
    index = read_json(prepared / "private_index.json")["records"]
    selected = {r["id"]: r["candidate_id"] for r in index if r["candidate_id"] in run["candidate_ids"] and r["split"] == expected_split}
    require(len(selected) == len(run["candidate_ids"]), "missing evaluation mapping")
    source = Path(vendor) / "data/ideas.jsonl"
    require(checksum(source) == manifest["source_sha256"], "outcome source changed")
    outcomes = []
    with source.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            ident = project_object(line, {"id"})
            if ident.get("id") not in selected:
                continue
            row = project_object(line, {"id", "parent_score", "new_score", "prompted_direction"})
            outcomes.append({
                "candidate_id": selected[row["id"]],
                "parent_log_loss": str(row["parent_score"]),
                "new_log_loss": str(row["new_score"]),
                "prompted_direction": row["prompted_direction"],
            })
    require(len(outcomes) == len(selected), "missing evaluation outcomes")
    prov = "real_holdout_outcomes_evaluation_only" if expected_split == "holdout" else "real_development_outcomes_evaluation_only"
    payload = {
        "provenance": prov,
        "split": expected_split,
        "complete_holdout_pool": (expected_split == "holdout"),
        "run_manifest_sha256": checksum(run_dir / "run_manifest.json"),
        "rows": outcomes,
    }
    write_json(out_path, payload)
    return len(outcomes)
