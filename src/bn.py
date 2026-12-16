"""Simple exact Bayesian network validator and solver.

Handles both:
- Study 1 (schema_version=1): fixed observed variables (plausibility, execution_risk)
- Study 2 (schema_version=2): model-authored observed variables (2 to 4 variables)

All probabilities use exact Python Fractions so there is zero rounding or sampling noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import json
from typing import Any

BOOL_STATES = ("false", "true")
TERTIARY_STATES = ("low", "medium", "high")


class BNError(ValueError):
    """Raised when a Bayesian network JSON fails validation."""


@dataclass
class Node:
    name: str
    kind: str  # "observed", "hidden", or "target"
    states: tuple[str, ...]
    parents: tuple[str, ...]
    # Maps parent state tuple, e.g. ("high", "low"), to {child_state: Fraction}
    cpt: dict[tuple[str, ...], dict[str, Fraction]]


@dataclass
class BayesianNetwork:
    schema_version: int
    task: str
    observed_schema: list[dict[str, Any]]
    nodes: dict[str, Node]
    order: tuple[str, ...]  # Topological order (parents always before children)

    @property
    def observed_names(self) -> tuple[str, ...]:
        return tuple(v["name"] for v in self.observed_schema)


def _to_fraction(val: Any, label: str) -> Fraction:
    """Convert a JSON number into an exact Fraction in [0, 1]."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BNError(f"{label}: expected number, got {val!r}")
    p = Fraction(str(val))
    if not (0 <= p <= 1):
        raise BNError(f"{label}: probability {p} outside [0, 1]")
    return p


def _toposort(nodes: dict[str, Node]) -> tuple[str, ...]:
    """Return nodes ordered so every parent appears before its children (rejects cycles)."""
    remaining = {name: set(node.parents) for name, node in nodes.items()}
    order: list[str] = []

    while remaining:
        # Pick any nodes whose parents are already placed
        ready = sorted(name for name, parents in remaining.items() if not parents)
        if not ready:
            raise BNError("Bayesian network graph contains a cycle")
        for name in ready:
            order.append(name)
            del remaining[name]
        for parents in remaining.values():
            parents.difference_update(ready)

    return tuple(order)


def parse_bn(raw_text: str, *, expected_task: str, schema_version: int) -> BayesianNetwork:
    """Parse and validate a Bayesian network JSON string."""
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise BNError(f"invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise BNError("spec must be a JSON object")
    if data.get("schema_version") != schema_version:
        raise BNError(f"schema_version must be {schema_version}")
    if data.get("task") != expected_task:
        raise BNError(f"task must be {expected_task!r}")

    # Step 1: Determine the allowed observed and hidden variables
    if schema_version == 1:
        obs_schema = [
            {"name": "plausibility", "states": list(TERTIARY_STATES)},
            {"name": "execution_risk", "states": list(TERTIARY_STATES)},
        ]
        allowed_hidden = {"h0", "h1", "h2"}
    else:
        obs_schema = data.get("observed_schema")
        if not isinstance(obs_schema, list) or not (2 <= len(obs_schema) <= 4):
            raise BNError("observed_schema must contain 2 to 4 variables")
        allowed_hidden = {"h0", "h1"}

    obs_states = {v["name"]: tuple(v["states"]) for v in obs_schema}
    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise BNError("nodes must be a non-empty list")

    # Step 2: Check each node's name, kind, states, and parent list
    node_states: dict[str, tuple[str, ...]] = {}
    node_info: dict[str, dict[str, Any]] = {}
    for entry in raw_nodes:
        name = entry.get("name")
        kind = entry.get("kind")
        parents = entry.get("parents", [])
        if name in node_info:
            raise BNError(f"duplicate node: {name}")
        if kind == "observed" and name in obs_states:
            states = obs_states[name]
        elif kind == "hidden" and name in allowed_hidden:
            states = BOOL_STATES
        elif kind == "target" and name == "improve":
            states = BOOL_STATES
        else:
            raise BNError(f"invalid node {name!r} with kind {kind!r}")
        if len(parents) > 3 or name in parents or len(set(parents)) != len(parents):
            raise BNError(f"{name}: invalid parent list {parents}")
        node_states[name] = states
        node_info[name] = entry

    if "improve" not in node_info or any(v not in node_info for v in obs_states):
        raise BNError("missing required observed node or target 'improve'")

    # Step 3: Build exact conditional probability tables (CPTs)
    nodes: dict[str, Node] = {}
    for name, entry in node_info.items():
        parents = tuple(entry["parents"])
        states = node_states[name]
        raw_cpt = entry.get("cpt", {})

        # Generate every valid combination of parent states (or one empty tuple if no parents)
        combos = [()] if not parents else list(product(*(node_states[p] for p in parents)))
        if set(raw_cpt.keys()) != {"|".join(c) for c in combos}:
            raise BNError(f"{name}: CPT keys do not match parent state combinations")

        cpt: dict[tuple[str, ...], dict[str, Fraction]] = {}
        for combo in combos:
            row = raw_cpt["|".join(combo)]
            if set(row.keys()) != set(states):
                raise BNError(f"{name}: CPT states mismatch")
            probs = {s: _to_fraction(row[s], f"{name}.{s}") for s in states}
            if sum(probs.values(), Fraction(0)) != 1:
                raise BNError(f"{name}[{'|'.join(combo)}]: probabilities must sum to 1")
            cpt[combo] = probs

        nodes[name] = Node(name=name, kind=entry["kind"], states=states, parents=parents, cpt=cpt)

    bn = BayesianNetwork(schema_version, expected_task, obs_schema, nodes, _toposort(nodes))

    # Step 4: Verify every possible combination of observed ratings has non-zero probability
    for combo in product(*(obs_states[n] for n in bn.observed_names)):
        _, mass = infer(bn, dict(zip(bn.observed_names, combo)))
        if mass <= 0:
            raise BNError(f"zero probability mass for observed evidence {combo}")

    return bn


def check_same_schema(prev: BayesianNetwork, curr: BayesianNetwork) -> None:
    """Ensure Study 2 revisions keep the exact same observed variable names and states."""
    prev_sig = [(v["name"], tuple(v["states"])) for v in prev.observed_schema]
    curr_sig = [(v["name"], tuple(v["states"])) for v in curr.observed_schema]
    if prev_sig != curr_sig:
        raise BNError("observed_schema changed during revision")


def infer(bn: BayesianNetwork, evidence: dict[str, str] | None = None) -> tuple[Fraction, Fraction]:
    """Compute exact P(improve='true' | evidence) by summing over all hidden/free states."""
    evidence = evidence or {}
    free_nodes = [n for n in bn.order if n not in evidence]

    total_mass = Fraction(0)
    improve_mass = Fraction(0)

    # Loop over every possible assignment of the unobserved variables
    for values in product(*(bn.nodes[n].states for n in free_nodes)):
        assignment = dict(evidence)
        assignment.update(zip(free_nodes, values))

        # Joint probability = product of P(node | parents) across all nodes
        joint = Fraction(1)
        for name in bn.order:
            node = bn.nodes[name]
            parent_vals = tuple(assignment[p] for p in node.parents)
            joint *= node.cpt[parent_vals][assignment[name]]
            if joint == 0:
                break

        total_mass += joint
        if assignment["improve"] == "true":
            improve_mass += joint

    if total_mass == 0:
        return Fraction(0), Fraction(0)
    return improve_mass / total_mass, total_mass


def arm_c_network(study1_cfg: dict[str, Any]) -> BayesianNetwork:
    """Build Study 1's fixed human baseline Bayesian network (Arm C, prior = 8/25 = 0.320)."""
    b = study1_cfg["arm_c_baseline"]
    ps, pe = b["priors"]["sound"], b["priors"]["execution_ok"]
    pl = b["plausibility_likelihood"]
    er = b["execution_risk_likelihood"]
    imp = b["improvement_probability"]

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
