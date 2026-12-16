"""Simple blind data loader and holdout outcome exporter for EV-estimation.

Prepares blind ML experiment proposals (keeping only idea text and parent train.py,
stripping all score/outcome fields, masking numeric log-loss values and model names,
and splitting whole trees into development vs. unseen holdout).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

# Regexes to mask numeric log-loss numbers inside parent train.py docstrings/comments
NUM_RE = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
SCORE_AFTER_LABEL = re.compile(rf"(?i)\b(log[\s_-]*loss|validation\s+score|cv\s+score|score)\b(\s*[:=]\s*|\s+is\s+|\s+of\s+){NUM_RE}")
SCORE_BEFORE_LABEL = re.compile(rf"(?i){NUM_RE}(\s+(?:multi-class\s+|3-class\s+|cv\s+|validation\s+|oof\s+)?log[\s_-]*loss\b)")
MODEL_NAMES = ("fable", "gpt", "kimi", "claude", "gemini", "openai", "anthropic", "moonshot")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _opaque_id(prefix: str, salt: str, raw: str) -> str:
    """Turn an upstream ID into a short anonymous hash so models never see writer names."""
    digest = hashlib.sha256(f"{salt}:{raw}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def sanitize_text(text: str, extra_ids: list[str] | None = None) -> str:
    """Replace numeric log-loss mentions with [SCORE] and hide model/node names."""
    clean = SCORE_AFTER_LABEL.sub(r"\1\2[SCORE]", text)
    clean = SCORE_BEFORE_LABEL.sub(r"[SCORE]\1", clean)
    for token in extra_ids or []:
        if token:
            clean = re.sub(re.escape(token), "[ID]", clean, flags=re.IGNORECASE)
    for name in MODEL_NAMES:
        clean = re.sub(rf"\b{name}\b", "[MODEL]", clean, flags=re.IGNORECASE)
    return clean


def prepare_task(task: str, vendor_dir: Path, out_dir: Path, salt: str = "blind-v1") -> dict[str, Any]:
    """Build blind development (fable) and holdout (gpt, kimi) input files for a task."""
    ideas_path = vendor_dir / "data" / "ideas.jsonl"
    code_root = vendor_dir / "data" / "code"
    desc_path = vendor_dir / "prompts" / f"{task}_description.txt"
    task_desc = desc_path.read_text(encoding="utf-8") if desc_path.is_file() else f"Kaggle task: {task} (minimize log loss)."

    splits: dict[str, list[dict[str, Any]]] = {"development": [], "holdout": []}
    roots: dict[str, dict[str, Any]] = {"development": {}, "holdout": {}}
    private_index: list[dict[str, Any]] = []

    for raw in read_jsonl(ideas_path):
        if raw.get("task_short") != task:
            continue

        # Whole-tree split: fable is reserved for development; gpt & kimi are unseen holdout
        tree = raw["tree"]
        split = "development" if tree.endswith("-fable") else "holdout"
        tree_id = _opaque_id("t", salt, tree)
        cand_id = _opaque_id("c", salt, raw["id"])
        parent_node = raw["parent_node"]
        node = raw["node"]
        level = int(raw.get("level", 1 if parent_node == "root" else 2))

        # Read ONLY the immediate parent's train.py (never the candidate's code diff or scores)
        parent_code = (code_root / tree / parent_node / "train.py").read_text(encoding="utf-8")
        parent_code = sanitize_text(parent_code, [tree, node, parent_node])
        idea_text = sanitize_text(raw.get("idea", ""), [tree, node, parent_node])

        # Save each tree's sanitized root train.py once (used by Study 2 to synthesize M_0)
        if tree_id not in roots[split]:
            root_code = (code_root / tree / "root" / "train.py").read_text(encoding="utf-8")
            roots[split][tree_id] = {
                "tree_id": tree_id,
                "task": task,
                "task_description": task_desc,
                "root_train_py": sanitize_text(root_code, [tree]),
            }

        # Blind candidate payload contains zero outcome scores or prompted_direction tags
        splits[split].append({
            "candidate_id": cand_id,
            "tree_id": tree_id,
            "level": level,
            "payload": {
                "task": task,
                "task_description": task_desc,
                "proposal": {"idea": idea_text},
                "parent_context": {"level": level, "parent_train_py": parent_code},
            },
        })

        # Private mapping used only during evaluation to join opaque IDs back to ground truth
        private_index.append({
            "candidate_id": cand_id,
            "id": raw["id"],
            "tree": tree,
            "tree_id": tree_id,
            "split": split,
            "level": level,
        })

    # Write blind inputs and private index
    for split in ("development", "holdout"):
        rows = sorted(splits[split], key=lambda r: (r["tree_id"], r["level"], r["candidate_id"]))
        write_jsonl(out_dir / f"{split}.inputs.jsonl", rows)
        write_json(out_dir / f"{split}.roots.json", {"task": task, "split": split, "trees": roots[split]})
    write_json(out_dir / "private_index.json", {"task": task, "rows": private_index})

    return {"task": task, "development": len(splits["development"]), "holdout": len(splits["holdout"])}


def load_level1_outcome(prepared_dir: Path, vendor_dir: Path, candidate_id: str) -> dict[str, Any]:
    """Reveal ONE Level-1 outcome during Study 2 online execution (blocks Level-2)."""
    index = {r["candidate_id"]: r for r in read_json(prepared_dir / "private_index.json")["rows"]}
    meta = index[candidate_id]
    if meta["level"] != 1:
        raise ValueError(f"Blocked: cannot reveal Level-2 candidate {candidate_id} during online execution")

    for raw in read_jsonl(vendor_dir / "data" / "ideas.jsonl"):
        if raw["id"] == meta["id"]:
            gain = float(raw["parent_score"]) - float(raw["new_score"])
            return {
                "candidate_id": candidate_id,
                "parent_log_loss": str(raw["parent_score"]),
                "new_log_loss": str(raw["new_score"]),
                "gain": round(gain, 6),
                "improved": gain > 0,
            }
    raise KeyError(f"Outcome not found for {candidate_id}")


def export_holdout_outcomes(prepared_dir: Path, run_dir: Path, vendor_dir: Path, out_path: Path) -> dict[str, Any]:
    """Reveal holdout ground-truth scores ONLY after every holdout candidate has predictions."""
    holdout_meta = [r for r in read_json(prepared_dir / "private_index.json")["rows"] if r["split"] == "holdout"]
    expected_ids = {r["candidate_id"] for r in holdout_meta}
    predicted_ids = {r["candidate_id"] for r in read_jsonl(run_dir / "predictions.jsonl")}

    missing = expected_ids - predicted_ids
    if missing:
        raise ValueError(f"Holdout reveal gate blocked: {len(missing)} candidates missing from predictions.jsonl")

    by_raw_id = {r["id"]: r for r in read_jsonl(vendor_dir / "data" / "ideas.jsonl")}
    rows = []
    for meta in sorted(holdout_meta, key=lambda r: r["candidate_id"]):
        raw = by_raw_id[meta["id"]]
        rows.append({
            "candidate_id": meta["candidate_id"],
            "parent_log_loss": str(raw["parent_score"]),
            "new_log_loss": str(raw["new_score"]),
            "prompted_direction": raw.get("prompted_direction"),
        })

    write_json(out_path, {"split": "holdout", "complete_holdout_pool": True, "rows": rows})
    return {"split": "holdout", "exported": len(rows), "out": str(out_path)}
