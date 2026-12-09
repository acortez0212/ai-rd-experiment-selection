"""Read vendor as inert data; project fields before decoding outcome values."""
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets

VERSION = "spooky-inputs/1"
TREES = ("spooky-fable", "spooky-gpt", "spooky-kimi")
META = {"id", "tree", "task_short", "node", "parent_node", "level", "metric", "lower_is_better", "writer"}
TEXT = {"title", "idea"}
EVENT = "The candidate has strictly lower 3-class log loss than its actual immediate parent; a tie is not improvement."
TASK = "Identify which of three authors wrote a passage. Evaluate the candidate relative to the supplied immediate-parent method."


class DataError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise DataError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def checksum(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def loads(text):
    def invalid(_):
        raise DataError("nonfinite JSON number")
    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid)


def read_json(path):
    return loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open() as stream:
        return [loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("x") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")


def project_object(text, allowed):
    """Skip nonselected JSON values lexically, without deserializing them.

    In particular, preparation never decodes parent_score/new_score, intended
    direction, or released eligibility. Nested skipped values and escaped strings
    are supported. The whole source fingerprint is checked separately.
    """
    require(len(text) <= 2_000_000, "source line exceeds size bound")
    decoder = json.JSONDecoder(object_pairs_hook=object_pairs, parse_float=Decimal)
    n = len(text)
    def white(i):
        while i < n and text[i].isspace():
            i += 1
        return i
    i = white(0)
    require(i < n and text[i] == "{", "source record must be an object")
    i += 1
    result, seen = {}, set()
    while True:
        i = white(i)
        if i < n and text[i] == "}":
            require(not text[i+1:].strip(), "trailing source content")
            return result
        require(i < n and text[i] == '"', "invalid source key")
        key, i = decoder.raw_decode(text, i)
        require(key not in seen, "duplicate source key")
        seen.add(key)
        i = white(i)
        require(i < n and text[i] == ":", "missing source colon")
        i = start = white(i + 1)
        quoted = escaped = False
        stack = []
        while i < n:
            c = text[i]
            if quoted:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c in "[{":
                stack.append(c)
                require(len(stack) <= 16, "source nesting exceeds bound")
            elif c in "]}":
                if not stack:
                    break
                require((stack.pop(), c) in (("[", "]"), ("{", "}")), "mismatched source delimiters")
            elif c == "," and not stack:
                break
            i += 1
        require(i > start and not quoted and not stack, "unterminated source value")
        if key in allowed:
            value_text = text[start:i].strip()
            result[key] = decoder.decode(value_text)
        require(i < n and text[i] in ",}", "missing source delimiter")
        if text[i] == "}":
            require(not text[i+1:].strip(), "trailing source content")
            return result
        i = white(i+1)
        require(i < n and text[i] != "}", "trailing source comma")


def load_spooky_metadata(source, expected_sha256):
    require(checksum(source) == expected_sha256, "source checksum differs from pinned release")
    rows = []
    with Path(source).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            task = project_object(line, {"task_short"})
            if task.get("task_short") == "spooky":
                rows.append(project_object(line, META | TEXT))
    require(checksum(source) == expected_sha256, "source changed during preparation")
    require(bool(rows), "no spooky records")
    return rows


def validate_joins(rows):
    by_node, ids = {}, set()
    for row in rows:
        require(set(row) == META | TEXT, "missing or unexpected projected fields")
        require(row["tree"] in TREES and row["task_short"] == "spooky", "unexpected task/tree")
        require(row["metric"] == "3-class log loss" and row["lower_is_better"] is True, "unexpected score direction")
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


_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
FORBIDDEN_FIELD = re.compile(r"\b(?:parent_score|new_score|change_sigma|prompted_direction|in_main_results|excluded_reason)\b", re.I)
MEASURED = re.compile(
    rf"(?:\b(?:achieved|obtained|scored|measured)\b[^\n]{{0,65}}(?<!\w){_NUMBER}|\b(?:log[ _-]?loss|auc|after[ _-]?score|before[ _-]?score)\s*(?:=|:|was|of)\s*(?<!\w){_NUMBER})",
    re.I,
)
INTENT = re.compile(r"\b(?:prompted|instructed|asked)\s+to\s+(?:improve|worsen)|\b(?:deliberately|intentionally)\s+(?:worsen|harm|degrade)", re.I)
# A number written just before the metric name, e.g. "(~0.42 log loss)", "(.42 log loss)", or "4.2e-1 log loss".
SCORE_MENTION = re.compile(rf"(?:[~≈]\s*)?(?<!\w){_NUMBER}(?=\s*log[ _-]?loss\b)", re.I)


def mask_scores(text):
    """Replace numbers stated as a log-loss value with [SCORE]; the metric name itself is kept."""
    return SCORE_MENTION.subn("[SCORE]", text)


def sanitize(text, identities):
    require(type(text) is str and len(text.encode()) <= 200000, "invalid or oversized prompt text")
    masked, count = text, 0
    for identity in sorted(set(identities), key=len, reverse=True):
        if identity:
            masked, hits = re.subn(re.escape(identity), "[IDENTITY]", masked, flags=re.I)
            count += hits
    flags = []
    if FORBIDDEN_FIELD.search(masked):
        flags.append("outcome_or_intent_field_in_text")
    if MEASURED.search(masked):
        flags.append("possible_measured_result_in_text")
    if INTENT.search(masked):
        flags.append("explicit_intended_direction_in_text")
    return masked, count, flags


def validate_blind(record):
    require(type(record) is dict and set(record) == {"candidate_id", "payload"}, "unexpected blind record keys")
    require(re.fullmatch("c_[a-f0-9]{20}", record["candidate_id"]) is not None, "nonopaque candidate ID")
    payload = record["payload"]
    require(type(payload) is dict and set(payload) == {"task", "task_description", "event", "proposal", "parent_context"}, "unexpected blind payload keys")
    require(payload["task"] == "spooky" and payload["task_description"] == TASK and payload["event"] == EVENT, "wrong task/event")
    require(type(payload["proposal"]) is dict and set(payload["proposal"]) == {"title", "idea"}, "unexpected proposal keys")
    require(type(payload["parent_context"]) is dict and set(payload["parent_context"]) == {"format", "text"}, "unexpected parent context keys")
    require(payload["parent_context"]["format"] == "inert_immediate_parent_training_source", "invalid parent context format")
    for text in (*payload["proposal"].values(), payload["parent_context"]["text"]):
        require(type(text) is str and bool(text.strip()), "empty blind evidence")
        _, _, flags = sanitize(text, ())
        require(not flags, "possible leakage in blind text")
        require(SCORE_MENTION.search(text) is None, "unmasked score in blind text")


def prepare(vendor, out_dir, expected_sha256, *, salt=None):
    vendor, out_dir = Path(vendor).resolve(), Path(out_dir)
    require(not out_dir.exists(), "prepared output already exists")
    source = vendor / "data/ideas.jsonl"
    require(source.resolve().is_relative_to(vendor), "source escapes vendor")
    rows = load_spooky_metadata(source, expected_sha256)
    joined = validate_joins(rows)
    require({r["tree"] for r in rows} == set(TREES), "release must contain all three spooky trees")
    salt = salt or secrets.token_hex(16)
    identities = [v for row in rows for v in (row["id"], row["tree"], row["node"], row["writer"])]
    opaque = {r["id"]: "c_" + sha256((salt + "\0" + r["id"]).encode()).hexdigest()[:20] for r in rows}
    require(len(set(opaque.values())) == len(rows), "opaque ID collision")
    duplicates = defaultdict(list)
    for row in rows:
        duplicates[" ".join(row["idea"].casefold().split())].append(row)
    cross_split_duplicates = {r["id"] for group in duplicates.values()
                              if any(r["tree"] == "spooky-fable" for r in group) and any(r["tree"] != "spooky-fable" for r in group)
                              for r in group}
    inputs = {"development": [], "holdout": []}
    mapping, reports, parent_hashes = [], [], {}
    for row in sorted(rows, key=lambda r: r["id"]):
        split = "development" if row["tree"] == "spooky-fable" else "holdout"
        candidate_id = opaque[row["id"]]
        flags = ["exact_duplicate_across_split"] if row["id"] in cross_split_duplicates else []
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
        mapping.append({k: row[k] for k in ("id", "tree", "node", "parent_node", "level")} | {"candidate_id": candidate_id, "split": split, "eligible": not flags})
        reports.append({"candidate_id": candidate_id, "split": split, "identity_replacements": replacements, "score_replacements": score_replacements,
                        "quarantined": bool(flags), "reason_codes": sorted(set(flags))})
        if not flags:
            blind = {"candidate_id": candidate_id, "payload": {"task": "spooky", "task_description": TASK, "event": EVENT,
                     "proposal": {"title": clean["title"], "idea": clean["idea"]},
                     "parent_context": {"format": "inert_immediate_parent_training_source", "text": clean["parent"]}}}
            validate_blind(blind)
            inputs[split].append(blind)
    require(bool(inputs["development"]), "no eligible development candidates")
    out_dir.mkdir(parents=True, exist_ok=False)
    for split, records in inputs.items():
        write_jsonl(out_dir / f"{split}.inputs.jsonl", records)
    write_json(out_dir / "private_index.json", {"salt": salt, "records": mapping})
    write_json(out_dir / "leakage_report.json", {"version": VERSION, "labels_decoded": False, "rows": reports,
               "semantic_duplicate_review_complete": False, "text_scan_is_not_a_proof_of_blindness": True})
    manifest = {"version": VERSION, "task": "spooky", "source_sha256": expected_sha256,
                "development_trees": ["spooky-fable"], "holdout_trees": ["spooky-gpt", "spooky-kimi"],
                "raw_counts": dict(Counter(m["split"] for m in mapping)), "eligible_counts": {k: len(v) for k, v in inputs.items()},
                "depth2_immediate_parent_joins_verified": joined, "outcome_values_decoded": False,
                "label_policy": "No labels or intended direction deserialized; extract separately during evaluation only.",
                "parent_source_sha256": parent_hashes,
                "files_sha256": {name: checksum(out_dir / name) for name in ("development.inputs.jsonl", "holdout.inputs.jsonl", "private_index.json", "leakage_report.json")}}
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def load_prepared(prepared, split="development"):
    prepared = Path(prepared)
    manifest = read_json(prepared / "manifest.json")
    require(manifest["version"] == VERSION and manifest["task"] == "spooky", "unsupported prepared manifest")
    require(manifest["development_trees"] == ["spooky-fable"] and set(manifest["holdout_trees"]) == {"spooky-gpt", "spooky-kimi"}, "invalid whole-tree split")
    filename = f"{split}.inputs.jsonl"
    require(split in ("development", "holdout"), "unknown split")
    require(checksum(prepared / filename) == manifest["files_sha256"][filename], "blind input checksum mismatch")
    rows = read_jsonl(prepared / filename)
    for row in rows:
        validate_blind(row)
    require(len({r["candidate_id"] for r in rows}) == len(rows) == manifest["eligible_counts"][split], "duplicate IDs or incorrect input count")
    return manifest, rows


def export_development_outcomes(vendor, prepared, run_manifest, out_path, *, root=None):
    """Evaluation-only extraction for development split (policy 5B).

    Never called by preparation or mock prediction runs. Works only for
    verified development runs (mock or live) and never decodes holdout rows.
    """
    from spooky_runner import verify_any_run
    run = verify_any_run(Path(run_manifest).parent, root=root)
    require(run["split"] == "development", "holdout outcome extraction is disabled in export_development_outcomes")
    prepared = Path(prepared)
    manifest, inputs = load_prepared(prepared, "development")
    require(run["prepared_manifest_sha256"] == checksum(prepared / "manifest.json"), "prepared manifest changed")
    require(set(run["candidate_ids"]) <= {r["candidate_id"] for r in inputs}, "run contains nondevelopment IDs")
    require(checksum(prepared / "private_index.json") == manifest["files_sha256"]["private_index.json"], "private index changed")
    index = read_json(prepared / "private_index.json")["records"]
    selected = {r["id"]: r["candidate_id"] for r in index if r["candidate_id"] in run["candidate_ids"] and r["split"] == "development"}
    require(len(selected) == len(run["candidate_ids"]), "missing evaluation mapping")
    source = Path(vendor) / "data/ideas.jsonl"
    require(checksum(source) == manifest["source_sha256"], "outcome source changed")
    outcomes = []
    with source.open() as stream:
        for line in stream:
            identity = project_object(line, {"id"})
            if identity.get("id") not in selected:
                continue  # No outcome values from any other row are decoded.
            row = project_object(line, {"id", "parent_score", "new_score", "prompted_direction"})
            outcomes.append({"candidate_id": selected[row["id"]], "parent_log_loss": str(row["parent_score"]),
                             "new_log_loss": str(row["new_score"]), "prompted_direction": row["prompted_direction"]})
    require(len(outcomes) == len(selected), "missing evaluation outcomes")
    write_json(out_path, {"provenance": "real_development_outcomes_evaluation_only", "split": "development", "rows": outcomes})
    return len(outcomes)


def export_holdout_outcomes(vendor, prepared, run_manifest, out_path, *, root=None):
    """Strict 5B complete-grid holdout reveal gate.

    Refuses to decode any holdout outcome unless a verified LIVE holdout run
    has frozen complete predictions for every eligible holdout candidate across
    all four models (all 24 holdout rows in the pinned release).
    """
    from spooky_runner import verify_live_run
    run_dir = Path(run_manifest).parent
    run = verify_live_run(run_dir, root=root)
    require(run["mode"] == "live" and run["api_calls"] > 0, "holdout outcome extraction requires a verified live run")
    require(run["split"] == "holdout", "run manifest is not a holdout run")
    require(run.get("holdout_complete_pool") is True, "holdout run is not marked as complete pool")
    prepared = Path(prepared)
    manifest, holdout_inputs = load_prepared(prepared, "holdout")
    require(run["prepared_manifest_sha256"] == checksum(prepared / "manifest.json"), "prepared manifest changed")
    require(run["holdout_inputs_sha256"] == manifest["files_sha256"]["holdout.inputs.jsonl"], "holdout inputs changed")
    expected_ids = {r["candidate_id"] for r in holdout_inputs}
    require(set(run["candidate_ids"]) == expected_ids, "partial holdout reveal is forbidden; all eligible holdout candidates must be frozen")
    require(checksum(prepared / "private_index.json") == manifest["files_sha256"]["private_index.json"], "private index changed")
    index = read_json(prepared / "private_index.json")["records"]
    selected = {r["id"]: r["candidate_id"] for r in index if r["candidate_id"] in expected_ids and r["split"] == "holdout"}
    require(len(selected) == len(expected_ids), "missing holdout evaluation mapping")
    source = Path(vendor) / "data/ideas.jsonl"
    require(checksum(source) == manifest["source_sha256"], "outcome source changed")
    outcomes = []
    with source.open() as stream:
        for line in stream:
            identity = project_object(line, {"id"})
            if identity.get("id") not in selected:
                continue  # Never decode outcomes outside the verified holdout pool.
            row = project_object(line, {"id", "parent_score", "new_score", "prompted_direction"})
            outcomes.append({"candidate_id": selected[row["id"]], "parent_log_loss": str(row["parent_score"]),
                             "new_log_loss": str(row["new_score"]), "prompted_direction": row["prompted_direction"]})
    require(len(outcomes) == len(selected), "missing holdout evaluation outcomes")
    write_json(out_path, {
        "provenance": "real_holdout_outcomes_evaluation_only",
        "split": "holdout",
        "complete_holdout_pool": True,
        "run_manifest_sha256": checksum(run_dir / "run_manifest.json"),
        "rows": outcomes,
    })
    return len(outcomes)
