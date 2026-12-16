"""Unified blind data preparation and holdout outcome reveal for EV-estimation.

Works identically for both Study 1 ('spooky') and Study 2 ('leaf').
Skips outcome fields lexically before JSON deserialization, masks numeric
log-loss values and writer identities, enforces whole-tree holdout splits,
and gates holdout outcome export on complete prediction coverage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

OUTCOME_FIELDS = {
    "score", "new_score", "parent_score", "change", "change_sigma", "sigma",
    "prompted_direction", "in_main_results", "excluded_reason", "diff",
}
NUM_RE = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
SCORE_PATTERNS = [
    re.compile(rf"(?i)\b(log[\s_-]*loss|validation\s+score|cv\s+score|score)\b(\s*[:=]\s*|\s+is\s+|\s+of\s+){NUM_RE}"),
    re.compile(rf"(?i){NUM_RE}(\s+(?:multi-class\s+|3-class\s+|cv\s+|validation\s+|oof\s+)?log[\s_-]*loss\b)"),
]
IDENTITY_WORDS = ("fable", "gpt", "kimi", "claude", "gemini", "openai", "anthropic", "moonshot")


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


def _salted_id(prefix: str, salt: str, raw: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'{salt}:{raw}'.encode()).hexdigest()[:12]}"


def _project_blind_json_line(line: str) -> dict[str, Any]:
    """Parse one JSON object while lexically skipping all outcome field values."""
    dec = json.JSONDecoder()
    n = len(line)
    i = 0

    def skip_ws(pos: int) -> int:
        while pos < n and line[pos] in " \t\r\n":
            pos += 1
        return pos

    def skip_val(pos: int) -> int:
        pos = skip_ws(pos)
        ch = line[pos]
        if ch == '"':
            pos += 1
            while pos < n:
                if line[pos] == "\\":
                    pos += 2
                elif line[pos] == '"':
                    return pos + 1
                else:
                    pos += 1
        elif ch in "{[":
            close = "}" if ch == "{" else "]"
            depth = 1
            pos += 1
            in_str = False
            while pos < n and depth:
                c = line[pos]
                if in_str:
                    if c == "\\":
                        pos += 2
                        continue
                    if c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == ch:
                        depth += 1
                    elif c == close:
                        depth -= 1
                pos += 1
            return pos
        else:
            while pos < n and line[pos] not in ",}] \t\r\n":
                pos += 1
            return pos
        raise ValueError("unterminated JSON value")

    i = skip_ws(i)
    if line[i] != "{":
        raise ValueError("expected JSON object")
    i = skip_ws(i + 1)
    out: dict[str, Any] = {}
    while i < n and line[i] != "}":
        key, i = dec.raw_decode(line, i)
        i = skip_ws(i)
        if line[i] != ":":
            raise ValueError("expected ':'")
        i = skip_ws(i + 1)
        if key in OUTCOME_FIELDS:
            i = skip_val(i)
        else:
            val, i = dec.raw_decode(line, i)
            out[key] = val
        i = skip_ws(i)
        if i < n and line[i] == ",":
            i = skip_ws(i + 1)
    return out


def sanitize_text(text: str, extra_tokens: list[str] | None = None) -> str:
    """Mask numeric log-loss mentions to [SCORE] and redact writer/node tokens."""
    out = SCORE_PATTERNS[0].sub(r"\1\2[SCORE]", text)
    out = SCORE_PATTERNS[1].sub(r"[SCORE]\1", out)
    for tok in extra_tokens or []:
        if tok:
            out = re.sub(re.escape(tok), "[ID]", out, flags=re.IGNORECASE)
    for word in IDENTITY_WORDS:
        out = re.sub(rf"\b{word}\b", "[MODEL]", out, flags=re.IGNORECASE)
    return out


def prepare_task(task: str, vendor_dir: Path, out_dir: Path, salt: str = "blind-v1") -> dict[str, Any]:
    """Prepare blind development (fable) and holdout (gpt, kimi) splits for a task."""
    ideas_path = vendor_dir / "data" / "ideas.jsonl"
    code_root = vendor_dir / "data" / "code"
    desc_path = vendor_dir / "prompts" / f"{task}_description.txt"
    task_desc = desc_path.read_text(encoding="utf-8") if desc_path.is_file() else f"Kaggle task: {task} (minimize log loss)."

    # Lexically project only the target task rows without decoding outcome values
    raw_rows: list[dict[str, Any]] = []
    for line in ideas_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or (f'"task_short": "{task}"' not in line and f'"task_short":"{task}"' not in line):
            continue
        row = _project_blind_json_line(line)
        if row.get("task_short") == task:
            raw_rows.append(row)

    by_split: dict[str, list[dict[str, Any]]] = {"development": [], "holdout": []}
    roots_by_split: dict[str, dict[str, Any]] = {"development": {}, "holdout": {}}
    private_index: list[dict[str, Any]] = []

    for row in raw_rows:
        tree = row["tree"]
        split = "development" if tree.endswith("-fable") else "holdout"
        tree_id = _salted_id("t", salt, tree)
        cand_id = _salted_id("c", salt, row["id"])
        parent_node = row["parent_node"]
        node = row["node"]
        level = int(row.get("level", 1 if parent_node == "root" else 2))

        parent_code_path = code_root / tree / parent_node / "train.py"
        parent_code = sanitize_text(parent_code_path.read_text(encoding="utf-8"), [tree, node, parent_node])
        idea_text = sanitize_text(row.get("idea", ""), [tree, node, parent_node])

        if tree_id not in roots_by_split[split]:
            root_code_path = code_root / tree / "root" / "train.py"
            roots_by_split[split][tree_id] = {
                "tree_id": tree_id,
                "task": task,
                "task_description": task_desc,
                "root_train_py": sanitize_text(root_code_path.read_text(encoding="utf-8"), [tree]),
            }

        by_split[split].append({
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
        private_index.append({
            "candidate_id": cand_id,
            "id": row["id"],
            "tree": tree,
            "tree_id": tree_id,
            "split": split,
            "level": level,
            "node": node,
            "parent_node": parent_node,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("development", "holdout"):
        rows = sorted(by_split[split], key=lambda r: (r["tree_id"], r["level"], r["candidate_id"]))
        write_jsonl(out_dir / f"{split}.inputs.jsonl", rows)
        write_json(out_dir / f"{split}.roots.json", {"task": task, "split": split, "trees": roots_by_split[split]})
    write_json(out_dir / "private_index.json", {"task": task, "rows": private_index})
    return {
        "task": task,
        "development": len(by_split["development"]),
        "holdout": len(by_split["holdout"]),
        "outcomes_decoded": False,
    }


def load_level1_outcome(prepared_dir: Path, vendor_dir: Path, candidate_id: str) -> dict[str, Any]:
    """Causal observer for Study 2: reveal ONE Level-1 outcome only (refuses Level-2)."""
    idx = {r["candidate_id"]: r for r in read_json(prepared_dir / "private_index.json")["rows"]}
    meta = idx[candidate_id]
    if meta["level"] != 1:
        raise ValueError(f"Refusing to reveal non-Level-1 candidate {candidate_id} during online execution")
    for row in read_jsonl(vendor_dir / "data" / "ideas.jsonl"):
        if row["id"] == meta["id"]:
            parent_ll = float(row["parent_score"])
            new_ll = float(row["new_score"])
            gain = parent_ll - new_ll
            return {
                "candidate_id": candidate_id,
                "parent_log_loss": str(row["parent_score"]),
                "new_log_loss": str(row["new_score"]),
                "gain": round(gain, 6),
                "improved": gain > 0,
            }
    raise KeyError(f"Outcome not found for {candidate_id}")


def export_holdout_outcomes(prepared_dir: Path, run_dir: Path, vendor_dir: Path, out_path: Path) -> dict[str, Any]:
    """Reveal holdout outcomes ONLY after all 24 holdout candidates appear in predictions.jsonl."""
    idx_rows = [r for r in read_json(prepared_dir / "private_index.json")["rows"] if r["split"] == "holdout"]
    expected_ids = {r["candidate_id"] for r in idx_rows}
    pred_ids = {r["candidate_id"] for r in read_jsonl(run_dir / "predictions.jsonl")}
    missing = expected_ids - pred_ids
    if missing:
        raise ValueError(f"Holdout reveal gate blocked: {len(missing)} candidates missing from predictions.jsonl")

    by_raw_id = {r["id"]: r for r in read_jsonl(vendor_dir / "data" / "ideas.jsonl")}
    out_rows = []
    for meta in sorted(idx_rows, key=lambda r: r["candidate_id"]):
        raw = by_raw_id[meta["id"]]
        out_rows.append({
            "candidate_id": meta["candidate_id"],
            "parent_log_loss": str(raw["parent_score"]),
            "new_log_loss": str(raw["new_score"]),
            "prompted_direction": raw.get("prompted_direction"),
        })
    result = {"split": "holdout", "complete_holdout_pool": True, "rows": out_rows}
    write_json(out_path, result)
    return {"split": "holdout", "exported": len(out_rows), "out": str(out_path)}
