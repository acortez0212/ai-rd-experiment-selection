"""Offline Markdown report generator for verified Spooky runs and score files."""
from pathlib import Path

from finite_bn import parse_spec
from spooky_data import read_json, require


def _fmt_num(entry):
    if entry is None:
        return "n/a"
    return f"{entry['value']:.4f}"


def _describe_authored_program(run_dir, index):
    path = Path(run_dir) / f"authored-{index:02d}.freeze.json"
    if not path.is_file():
        return {"hidden": "-", "edges": "-", "distinct": "-", "constant": "-"}
    item = read_json(path)
    net = parse_spec(item["text"])
    edges = []
    for node in net.nodes:
        for parent in node.parents:
            edges.append(f"{parent}->{node.name}")
    diag = item["receipt"]["diagnostics"]
    return {
        "hidden": str(item["receipt"]["hidden_nodes"]),
        "edges": ", ".join(edges) if edges else "(none)",
        "distinct": str(diag["distinct_probabilities"]),
        "constant": "yes" if diag["constant_forecast"] else "no",
    }


def generate_report(run_dir, scores_path, out_path):
    """Render a concise Markdown summary of verified run artifacts and scores."""
    run_dir, scores_path, out_path = Path(run_dir), Path(scores_path), Path(out_path)
    require(not out_path.exists(), "report output already exists; choose a fresh name")
    manifest = read_json(run_dir / "run_manifest.json")
    scores = read_json(scores_path)
    lines = [
        f"# Spooky Experiment Report ({manifest['mode']} / {manifest['split']})",
        "",
        f"- **Scientific results:** `{scores.get('scientific_results', False)}`",
        f"- **Split:** `{manifest['split']}` ({scores['prediction_pool_size']} candidates)",
        f"- **Common all-models × all-arms pool:** `{scores['common_all_models_all_arms_n']}` candidates",
        f"- **API calls:** `{manifest['api_calls']}`",
        f"- **Outcomes provenance:** `{scores.get('outcomes_provenance', 'unknown')}`",
    ]
    if "usage_summary" in manifest:
        usage = manifest["usage_summary"]
        lines.append(f"- **Total USD spend:** `${usage['total_cost_usd']}` (cap `${usage['budget_cap_usd']}`)")
    if not scores.get("scientific_results"):
        lines.extend(["", "> **Warning:** Engineering/mock check only — not scientific model performance."])

    lines.extend([
        "",
        "## Primary Comparison: Brier Score & Top-3 Regret (Matched All-Arms Pool)",
        "",
        "| Model | Matched n | Arm A Brier | Arm B Brier | Arm C Brier | Arm A Regret@3 | Arm B Regret@3 | Arm C Regret@3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for model_id in manifest["model_ids"]:
        m = scores["models"][model_id]
        arms = m["arms"]
        brier = [arms[a]["matched_all_arms_pool"]["brier"] if arms[a]["matched_all_arms_pool"] else None for a in "ABC"]
        regret = [arms[a]["matched_all_arms_pool"]["selection"]["regret_at_3"] if arms[a]["matched_all_arms_pool"] else None for a in "ABC"]
        lines.append(
            f"| `{model_id}` | {m['matched_all_arms_n']}/{m['requested_n']} | "
            f"{_fmt_num(brier[0])} | {_fmt_num(brier[1])} | {_fmt_num(brier[2])} | "
            f"{_fmt_num(regret[0])} | {_fmt_num(regret[1])} | {_fmt_num(regret[2])} |"
        )

    lines.extend([
        "",
        "## Arm B Authored Programs & Coverage",
        "",
        "| Model | Authorship | Attempts | Hidden | Distinct Ps | Constant? | DAG Edges | Valid (A / B / C) |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | --- |",
    ])
    for index, model_id in enumerate(manifest["model_ids"]):
        auth = manifest["authorship"][model_id]
        prog = _describe_authored_program(run_dir, index) if auth["status"] == "ok" else {"hidden": "-", "edges": "-", "distinct": "-", "constant": "-"}
        m = scores["models"][model_id]["arms"]
        cov = f"{m['A']['valid_n']} / {m['B']['valid_n']} / {m['C']['valid_n']}"
        lines.append(
            f"| `{model_id}` | `{auth['status']}` | {auth['attempts']} | {prog['hidden']} | "
            f"{prog['distinct']} | {prog['constant']} | {prog['edges']} | {cov} |"
        )

    if "usage_summary" in manifest and manifest["usage_summary"].get("by_model"):
        lines.extend([
            "",
            "## Token Usage & Cost",
            "",
            "| Model | Calls | Prompt Tokens | Completion Tokens | Reasoning Tokens | Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for model_id in manifest["model_ids"]:
            stats = manifest["usage_summary"]["by_model"].get(model_id)
            if stats:
                lines.append(
                    f"| `{model_id}` | {stats['calls']} | {stats['prompt_tokens']} | "
                    f"{stats['completion_tokens']} | {stats['reasoning_tokens']} | `${stats['cost_usd']}` |"
                )

    lines.extend([
        "",
        "## Descriptive `prompted_direction == improve` Subset (Matched Pool)",
        "",
        "| Model | Improve n | Arm A Brier | Arm B Brier | Arm C Brier |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for model_id in manifest["model_ids"]:
        sub = scores["models"][model_id]["improve_direction_subset"]
        s_arms = sub["arms"]
        sb = [s_arms[a]["matched_pool"]["brier"] if s_arms[a]["matched_pool"] else None for a in "ABC"]
        lines.append(
            f"| `{model_id}` | {s_arms['A']['matched_n']}/{sub['eligible_n']} | "
            f"{_fmt_num(sb[0])} | {_fmt_num(sb[1])} | {_fmt_num(sb[2])} |"
        )

    lines.extend([
        "",
        "## Metric & Tie Notes",
        "",
        f"- {scores['metric_interpretation']}",
        f"- {scores['tie_policy']}",
        "",
    ])
    with out_path.open("x") as stream:
        stream.write("\n".join(lines))
    return out_path
