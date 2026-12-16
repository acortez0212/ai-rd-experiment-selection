"""Exact rational Bayesian network validator and inference engine.

Supports both Study 1 (schema_version=1, fixed plausibility/execution_risk)
and Study 2 (schema_version=2, LLM-authored 2-4 observed variables).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import json
import re
from typing import Any

BOOL_STATES = ("false", "true")
TERTIARY_STATES = ("low", "medium", "high")
PROB_RE = re.compile(r"^(?:0(?:\.\d{1,12})?|1(?:\.0{1,12})?)$")
SNAKE_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")


class BNError(ValueError):
    """Raised when a Bayesian network JSON specification is invalid."""


@dataclass(frozen=True)
class Node:
    name: str
    kind: str  # "observed" | "hidden" | "target"
    states: tuple[str, ...]
    parents: tuple[str, ...]
    cpt: dict[tuple[str, ...], dict[str, Fraction]]
    description: str = ""


@dataclass(frozen=True)
class BayesianNetwork:
    schema_version: int
    task: str
    observed_schema: list[dict[str, Any]]
    nodes: dict[str, Node]
    order: tuple[str, ...]
    revision_note: str = ""

    @property
    def observed_names(self) -> tuple[str, ...]:
        return tuple(v["name"] for v in self.observed_schema)

    @property
    def hidden_names(self) -> tuple[str, ...]:
        return tuple(n for n, node in self.nodes.items() if node.kind == "hidden")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise BNError(msg)


def parse_strict_json(raw: str) -> Any:
    """Parse strict JSON without NaN/Infinity or duplicate keys, keeping raw decimals."""
    def no_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            _check(k not in out, f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def bad_const(token: str) -> None:
        raise BNError(f"non-standard JSON constant: {token}")

    try:
        return json.loads(
            raw,
            object_pairs_hook=no_dupes,
            parse_float=lambda s: ("__num__", s),
            parse_int=lambda s: ("__int__", s),
            parse_constant=bad_const,
        )
    except json.JSONDecodeError as exc:
        raise BNError(f"malformed JSON: {exc}") from exc


def _unwrap_int(val: Any, label: str) -> int:
    _check(isinstance(val, tuple) and val[0] == "__int__", f"{label} must be an integer")
    return int(val[1])


def _parse_prob(val: Any, label: str) -> Fraction:
    _check(isinstance(val, tuple) and val[0] in ("__int__", "__num__"), f"{label} must be a plain number")
    token = val[1]
    _check(bool(PROB_RE.fullmatch(token)), f"{label} invalid probability format: {token}")
    p = Fraction(token)
    _check(0 <= p <= 1, f"{label} out of [0, 1]")
    return p


def _toposort(nodes: dict[str, Node]) -> tuple[str, ...]:
    indeg = {n: len(node.parents) for n, node in nodes.items()}
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for n, node in nodes.items():
        for p in node.parents:
            children[p].append(n)
    ready = sorted(n for n, d in indeg.items() if d == 0)
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                ready.append(ch)
                ready.sort()
    _check(len(order) == len(nodes), "graph contains a cycle")
    return tuple(order)


def parse_bn(raw_text: str, *, expected_task: str, schema_version: int) -> BayesianNetwork:
    """Validate and parse a Study 1 (v1) or Study 2 (v2) Bayesian network JSON string."""
    _check(isinstance(raw_text, str) and len(raw_text.encode("utf-8")) <= 131072, "spec too large or not string")
    data = parse_strict_json(raw_text)
    _check(isinstance(data, dict), "spec must be a JSON object")
    _check(_unwrap_int(data.get("schema_version"), "schema_version") == schema_version, f"schema_version must be {schema_version}")
    _check(data.get("task") == expected_task, f"task must be {expected_task!r}")

    if schema_version == 1:
        _check(set(data.keys()) == {"schema_version", "task", "nodes"}, "unexpected top-level keys for v1")
        obs_schema = [
            {"name": "plausibility", "states": list(TERTIARY_STATES)},
            {"name": "execution_risk", "states": list(TERTIARY_STATES)},
        ]
        allowed_hidden = {"h0", "h1", "h2"}
        revision_note = ""
    else:
        _check(set(data.keys()) <= {"schema_version", "task", "observed_schema", "nodes", "revision_note"}, "unexpected top-level keys for v2")
        obs_schema = data.get("observed_schema")
        _check(isinstance(obs_schema, list) and 2 <= len(obs_schema) <= 4, "observed_schema must have 2..4 variables")
        seen_obs: set[str] = set()
        state_product = 1
        for item in obs_schema:
            _check(isinstance(item, dict), "observed_schema entry must be an object")
            name = item.get("name")
            states = item.get("states")
            _check(isinstance(name, str) and bool(SNAKE_RE.fullmatch(name)), f"invalid variable name: {name!r}")
            _check(name not in {"improve", "h0", "h1", "h2"} and name not in seen_obs, f"reserved or duplicate variable: {name}")
            _check(isinstance(states, list) and 2 <= len(states) <= 5 and len(set(states)) == len(states), f"invalid states for {name}")
            _check(all(isinstance(s, str) and bool(SNAKE_RE.fullmatch(s)) for s in states), f"states for {name} must be snake_case")
            seen_obs.add(name)
            state_product *= len(states)
        _check(state_product <= 125, f"observed state space {state_product} exceeds 125")
        allowed_hidden = {"h0", "h1"}
        revision_note = data.get("revision_note", "") if isinstance(data.get("revision_note", ""), str) else ""

    obs_states = {v["name"]: tuple(v["states"]) for v in obs_schema}
    raw_nodes = data.get("nodes")
    _check(isinstance(raw_nodes, list) and raw_nodes, "nodes must be a non-empty list")

    # First pass: collect node names, kinds, states, and parents
    meta: dict[str, tuple[str, tuple[str, ...], tuple[str, ...], dict[str, Any], str]] = {}
    for entry in raw_nodes:
        _check(isinstance(entry, dict), "node must be an object")
        name, kind, parents, cpt = entry.get("name"), entry.get("kind"), entry.get("parents"), entry.get("cpt")
        _check(isinstance(name, str) and name not in meta, f"duplicate or invalid node name: {name!r}")
        if kind == "observed":
            _check(name in obs_states, f"undeclared observed node: {name}")
            states = obs_states[name]
        elif kind == "hidden":
            _check(name in allowed_hidden, f"invalid hidden node name: {name}")
            states = BOOL_STATES
        elif kind == "target":
            _check(name == "improve", "target node must be named 'improve'")
            states = BOOL_STATES
        else:
            raise BNError(f"unknown node kind: {kind!r}")
        _check(isinstance(parents, list) and len(parents) <= 3, f"{name}: parents must be a list of <=3 names")
        _check(all(isinstance(p, str) for p in parents) and parents == sorted(set(parents)), f"{name}: parents must be unique and sorted")
        _check(name not in parents, f"{name}: self-edge forbidden")
        _check(isinstance(cpt, dict), f"{name}: cpt must be an object")
        desc = entry.get("description", "") if isinstance(entry.get("description", ""), str) else ""
        meta[name] = (kind, states, tuple(parents), cpt, desc)

    _check("improve" in meta and all(n in meta for n in obs_states), "missing required observed or target node")

    # Second pass: validate parent references & exact CPT tables
    nodes: dict[str, Node] = {}
    for name, (kind, states, parents, raw_cpt, desc) in meta.items():
        _check(all(p in meta for p in parents), f"{name}: references unknown parent")
        combos = [()] if not parents else list(product(*(meta[p][1] for p in parents)))
        expected_keys = {"|".join(c) for c in combos}
        _check(set(raw_cpt.keys()) == expected_keys, f"{name}: CPT keys mismatch parent combinations")
        parsed_cpt: dict[tuple[str, ...], dict[str, Fraction]] = {}
        for combo in combos:
            row = raw_cpt["|".join(combo)]
            _check(isinstance(row, dict) and set(row.keys()) == set(states), f"{name}[{'|'.join(combo)}]: states mismatch")
            probs = {s: _parse_prob(row[s], f"{name}[{'|'.join(combo)}].{s}") for s in states}
            _check(sum(probs.values(), Fraction(0)) == 1, f"{name}[{'|'.join(combo)}]: probabilities must sum to 1")
            parsed_cpt[combo] = probs
        nodes[name] = Node(name=name, kind=kind, states=states, parents=parents, cpt=parsed_cpt, description=desc)

    bn = BayesianNetwork(schema_version, expected_task, obs_schema, nodes, _toposort(nodes), revision_note)

    # Verify strictly positive evidence mass for every observed state combination
    for combo in product(*(obs_states[n] for n in bn.observed_names)):
        ev = dict(zip(bn.observed_names, combo))
        _, mass = infer(bn, ev)
        _check(mass > 0, f"zero evidence mass for {ev}")
    return bn


def check_same_schema(prev: BayesianNetwork, curr: BayesianNetwork) -> None:
    """Require Study 2 revisions to keep the exact same observed variable names and states."""
    p_sig = [(v["name"], tuple(v["states"])) for v in prev.observed_schema]
    c_sig = [(v["name"], tuple(v["states"])) for v in curr.observed_schema]
    _check(p_sig == c_sig, "observed_schema must remain identical across revisions")


def infer(bn: BayesianNetwork, evidence: dict[str, str] | None = None) -> tuple[Fraction, Fraction]:
    """Exact rational enumeration returning (P(improve='true' | evidence), P(evidence))."""
    evidence = evidence or {}
    free = [n for n in bn.order if n not in evidence]
    total_mass = Fraction(0)
    true_mass = Fraction(0)
    for values in product(*(bn.nodes[n].states for n in free)):
        assign = dict(evidence)
        assign.update(zip(free, values))
        prob = Fraction(1)
        for n in bn.order:
            node = bn.nodes[n]
            prob *= node.cpt[tuple(assign[p] for p in node.parents)][assign[n]]
            if prob == 0:
                break
        total_mass += prob
        if assign["improve"] == "true":
            true_mass += prob
    if total_mass == 0:
        return Fraction(0), Fraction(0)
    return true_mass / total_mass, total_mass


def arm_c_network(cfg: dict[str, Any]) -> BayesianNetwork:
    """Build Study 1's fixed a priori Arm C baseline BN from config/study1.json."""
    b = cfg["arm_c_baseline"]
    ps, pe = b["priors"]["sound"], b["priors"]["execution_ok"]
    pl, er, imp = b["plausibility_likelihood"], b["execution_risk_likelihood"], b["improvement_probability"]
    spec = {
        "schema_version": 1,
        "task": "spooky",
        "nodes": [
            {"name": "h0", "kind": "hidden", "parents": [], "cpt": {"": {"false": round(1 - ps, 12), "true": ps}}},
            {"name": "h1", "kind": "hidden", "parents": [], "cpt": {"": {"false": round(1 - pe, 12), "true": pe}}},
            {"name": "plausibility", "kind": "observed", "parents": ["h0"], "cpt": {"false": pl["unsound"], "true": pl["sound"]}},
            {"name": "execution_risk", "kind": "observed", "parents": ["h1"], "cpt": {"false": er["execution_problem"], "true": er["execution_ok"]}},
            {
                "name": "improve", "kind": "target", "parents": ["h0", "h1"],
                "cpt": {
                    "false|false": {"false": round(1 - imp["unsound_and_execution_problem"], 12), "true": imp["unsound_and_execution_problem"]},
                    "false|true":  {"false": round(1 - imp["unsound_and_execution_ok"], 12),      "true": imp["unsound_and_execution_ok"]},
                    "true|false":  {"false": round(1 - imp["sound_and_execution_problem"], 12),   "true": imp["sound_and_execution_problem"]},
                    "true|true":   {"false": round(1 - imp["sound_and_execution_ok"], 12),        "true": imp["sound_and_execution_ok"]},
                },
            },
        ],
    }
    return parse_bn(json.dumps(spec), expected_task="spooky", schema_version=1)
