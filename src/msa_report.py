"""Offline Markdown report generator for Study 2 (Sequential MSA on leaf)."""
from fractions import Fraction
from pathlib import Path

from spooky_data import read_json, require


def _fmt(entry):
    return "n/a" if entry is None else f"{entry['value']:.4f}"


def generate_msa_report(run_dir, scores_path, out_path):
    run_dir, scores_path, out_path = Path(run_dir), Path(scores_path), Path(out_path)
    require(not out_path.exists(), "report output already exists")
    manifest = read_json(run_dir / "run_manifest.json")
    scores = read_json(scores_path)
    pc = scores["pool_counts"]
    lines = [
        f"# Study 2 MSA Report — Leaf Classification ({manifest['mode']} / {manifest['split']})",
        "",
        f"- **Scientific results:** `{scores['scientific_results']}`",
        f"- **Split:** `{manifest['split']}` ({pc['all']} total: {pc['level_1']} Level-1, {pc['level_2']} Level-2)",
        f"- **Common Level-2 all-models × all-arms pool:** `{pc['common_level_2']}` / `{pc['level_2']}`",
        f"- **API calls:** `{manifest['api_calls']}`",
        f"- **Total USD spend:** `${manifest['usage_summary']['total_cost_usd']}` (cap `${manifest['usage_summary']['budget_cap_usd']}`)",
    ]
    if not scores["scientific_results"]:
        lines.extend(["", "> **Warning:** Engineering/mock check only — not scientific model performance."])

    lines.extend([
        "",
        "## 1. Primary Comparison: Unseen Level-2 Holdout (Matched All-Arms Pool)",
        "",
        "| Model | Matched L2 | A1 Direct (0-shot) | A2 Direct (+L1 hist) | B1 Static M_0 | B2 Revised M_4 | B2 Regret@3 | A2 Regret@3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in manifest["model_ids"]:
        md = scores["models"][m]
        l2 = md["level_2_primary"]
        briers = [l2[a]["matched_all_arms_pool"]["brier"] if l2[a]["matched_all_arms_pool"] else None for a in ("A1", "A2", "B1", "B2")]
        r_b2 = l2["B2"]["matched_all_arms_pool"]["selection"]["regret_at_3"] if l2["B2"]["matched_all_arms_pool"] else None
        r_a2 = l2["A2"]["matched_all_arms_pool"]["selection"]["regret_at_3"] if l2["A2"]["matched_all_arms_pool"] else None
        lines.append(
            f"| `{m}` | {md['matched_level_2_n']}/{pc['level_2']} | "
            f"{_fmt(briers[0])} | {_fmt(briers[1])} | {_fmt(briers[2])} | {_fmt(briers[3])} | {_fmt(r_b2)} | {_fmt(r_a2)} |"
        )

    lines.extend([
        "",
        "## 2. Full Cohort (Level 1 + Level 2 Combined, Matched Pool)",
        "",
        "| Model | Matched All | A1 Brier | A2 Brier | B1 Static M_0 | B2 Sequential M_t |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in manifest["model_ids"]:
        md = scores["models"][m]
        ac = md["all_candidates"]
        vals = [ac[a]["matched_all_arms_pool"]["brier"] if ac[a]["matched_all_arms_pool"] else None for a in ("A1", "A2", "B1", "B2")]
        lines.append(f"| `{m}` | {md['matched_all_n']}/{pc['all']} | {_fmt(vals[0])} | {_fmt(vals[1])} | {_fmt(vals[2])} | {_fmt(vals[3])} |")

    lines.extend([
        "",
        "## 3. Sequential Model Synthesis & Revision Trajectory (M_0 -> M_4)",
        "",
        "| Model | Tree | Stage | Status (Att.) | Hidden | Implied Prior | Distinct Ps | Revision Note |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ])
    for m in manifest["model_ids"]:
        for tid in manifest["tree_ids"]:
            stages = manifest["synthesis"][m][tid]
            for st_name in sorted(stages):
                st = stages[st_name]
                if st.get("status") == "ok":
                    prior = f"{float(Fraction(st['implied_prior'])):.3f}"
                    dist = str(st["diagnostics"]["distinct_probabilities"])
                    hid = str(st["hidden_nodes"])
                    note = (st.get("revision_note") or "").replace("\n", " ").replace("|", "/")[:110]
                else:
                    prior, dist, hid, note = "-", "-", "-", st.get("reason", "")
                lines.append(f"| `{m}` | `{tid}` | `{st_name}` | `{st.get('status')}` ({st.get('attempts')}) | {hid} | {prior} | {dist} | {note} |")

    lines.extend([
        "",
        "## 4. Authored Observed Variable Usage (Collapse Diagnostic)",
        "",
    ])
    for m in manifest["model_ids"]:
        lines.append(f"- **`{m}`:**")
        for vk, counts in scores["models"][m]["variable_state_usage"].items():
            summary = ", ".join(f"`{s}`={c}" for s, c in sorted(counts.items()))
            lines.append(f"  - `{vk}`: {summary}")

    if manifest["usage_summary"].get("by_model"):
        lines.extend([
            "",
            "## 5. Token Usage & Cost",
            "",
            "| Model | Calls | Prompt Tokens | Completion Tokens | Reasoning Tokens | Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for m in manifest["model_ids"]:
            st = manifest["usage_summary"]["by_model"].get(m)
            if st:
                lines.append(f"| `{m}` | {st['calls']} | {st['prompt_tokens']} | {st['completion_tokens']} | {st['reasoning_tokens']} | `${st['cost_usd']}` |")

    lines.append("")
    with out_path.open("x") as stream:
        stream.write("\n".join(lines))
    return out_path
