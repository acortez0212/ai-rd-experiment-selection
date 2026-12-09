"""Trusted generalized finite Bayesian-network interpreter for Study 2 (MSA).

Unlike Study 1's fixed two-rating schema, Study 2 allows each LLM to synthesize
its own 2..4 observed variables (each with 2..5 discrete states and rubric
definitions), 0..2 binary hidden variables (h0, h1), an arbitrary acyclic DAG
(<=3 parents per node), and exact rational CPTs, and to revise structure/CPTs
sequentially after observing Level-1 outcomes while preserving its observed
variable schema. Authored input is strict JSON data, never executed code.
"""
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import prod
import re

VERSION = "finite-bn-msa/1"
MAX_BYTES = 131072
MAX_DEPTH = 8
MIN_OBSERVED = 2
MAX_OBSERVED = 4
MIN_STATES = 2
MAX_STATES = 5
MAX_EVIDENCE_GRID = 125
MAX_HIDDEN = 2
MAX_PARENTS = 3
BINARY = ("false", "true")
HIDDEN_NAMES = frozenset(("h0", "h1"))
_IDENT = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
_STATE = re.compile(r"^[a-z][a-z0-9_]{0,23}$")


class MsaSpecError(ValueError):
    """Invalid MSA Bayesian-network specification or freeze mismatch."""


def _require(condition, message):
    if not condition:
        raise MsaSpecError(message)


def _keys(value, expected, where, optional=()):
    _require(type(value) is dict, f"{where}: expected JSON object")
    keys = set(value)
    req = set(expected)
    opt = set(optional)
    _require(req <= keys <= (req | opt), f"{where}: unexpected or missing keys")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def _integer(token):
    _require(token in ("0", "1", "2"), "only integer literals 0, 1, and 2 are allowed")
    return int(token)


def _decimal(token):
    _require(re.fullmatch(r"(?:0|1)\.[0-9]{1,12}", token) is not None,
             "use nonnegative plain decimals with at most 12 decimal places; no scientific notation")
    return Decimal(token)


def _constant(token):
    raise MsaSpecError(f"non-JSON numeric constant: {token}")


def _bounded_json(text):
    _require(type(text) is str, "specification must be UTF-8 JSON text")
    _require(len(text) <= MAX_BYTES, "specification exceeds byte limit")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise MsaSpecError("specification is not valid UTF-8 text") from exc
    _require(size <= MAX_BYTES, "specification exceeds byte limit")
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            _require(depth <= MAX_DEPTH, "JSON nesting exceeds depth limit")
        elif char in "]}":
            depth -= 1
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_int=_integer,
                          parse_float=_decimal, parse_constant=_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise MsaSpecError("malformed JSON") from exc


def _canonical(value):
    if type(value) is dict:
        return "{" + ",".join(json.dumps(k) + ":" + _canonical(value[k]) for k in sorted(value)) + "}"
    if type(value) is list:
        return "[" + ",".join(_canonical(v) for v in value) + "]"
    if type(value) is Decimal:
        text = format(value, "f").rstrip("0").rstrip(".")
        return text or "0"
    if type(value) in (str, int):
        return json.dumps(value, ensure_ascii=True, allow_nan=False)
    raise MsaSpecError("unsupported value in canonical specification")


def _probability(value):
    _require(type(value) in (int, Decimal) and value != 2, "CPT probabilities must be plain JSON numbers in [0,1]")
    number = Fraction(value)
    _require(0 <= number <= 1, "CPT probability is outside [0,1]")
    return number


@dataclass(frozen=True)
class ObservedVar:
    name: str
    question: str
    states: tuple
    state_definitions: tuple  # tuple of (state, definition)


@dataclass(frozen=True)
class MsaNode:
    name: str
    kind: str
    parents: tuple
    states: tuple
    rows: tuple  # tuple of (parent_state_tuple, prob_fraction_tuple)
    description: str = ""


@dataclass(frozen=True)
class MsaNetwork:
    task: str
    observed_schema: tuple  # tuple of ObservedVar sorted by name
    nodes: tuple            # tuple of MsaNode sorted by name
    topological_order: tuple
    canonical_json: str
    spec_sha256: str
    revision_note: str = ""

    @property
    def observed_names(self):
        return tuple(v.name for v in self.observed_schema)

    def rubric_dict(self):
        return [
            {
                "name": v.name,
                "question": v.question,
                "states": list(v.states),
                "state_definitions": dict(v.state_definitions),
            }
            for v in self.observed_schema
        ]


def parse_msa_spec(text, *, expected_task="leaf"):
    raw = _bounded_json(text)
    _keys(raw, {"schema_version", "task", "observed_schema", "nodes"}, "spec", optional={"revision_note"})
    _require(type(raw["schema_version"]) is int and raw["schema_version"] == 2, "schema_version must be 2")
    _require(raw["task"] == expected_task, f"task must be {expected_task}")
    revision_note = raw.get("revision_note", "")
    _require(type(revision_note) is str and len(revision_note) <= 1000, "revision_note must be a string <= 1000 chars")

    raw_schema = raw["observed_schema"]
    _require(type(raw_schema) is list and MIN_OBSERVED <= len(raw_schema) <= MAX_OBSERVED,
             f"observed_schema must declare {MIN_OBSERVED} to {MAX_OBSERVED} variables")
    obs_by_name = {}
    for item in raw_schema:
        _keys(item, {"name", "question", "states", "state_definitions"}, "observed_schema item")
        name = item["name"]
        _require(type(name) is str and _IDENT.fullmatch(name) is not None, "invalid observed variable name")
        _require(name not in ("improve", *HIDDEN_NAMES), "observed variable cannot use reserved name")
        _require(name not in obs_by_name, "duplicate observed variable name")
        question = item["question"]
        _require(type(question) is str and 1 <= len(question.strip()) <= 400, "invalid observed variable question")
        states = item["states"]
        _require(type(states) is list and MIN_STATES <= len(states) <= MAX_STATES,
                 f"{name}: states must have {MIN_STATES} to {MAX_STATES} entries")
        _require(all(type(s) is str and _STATE.fullmatch(s) is not None for s in states), f"{name}: invalid state name")
        _require(len(set(states)) == len(states), f"{name}: duplicate state names")
        defs = item["state_definitions"]
        _keys(defs, set(states), f"{name} state_definitions")
        _require(all(type(defs[s]) is str and 1 <= len(defs[s].strip()) <= 300 for s in states),
                 f"{name}: invalid state definition")
        obs_by_name[name] = ObservedVar(
            name=name, question=question.strip(), states=tuple(states),
            state_definitions=tuple((s, defs[s].strip()) for s in states),
        )

    grid_size = prod(len(v.states) for v in obs_by_name.values())
    _require(grid_size <= MAX_EVIDENCE_GRID,
             f"product of observed state counts ({grid_size}) exceeds limit {MAX_EVIDENCE_GRID}")

    allowed_names = set(obs_by_name) | {"improve"} | set(HIDDEN_NAMES)
    entries = raw["nodes"]
    _require(type(entries) is list and len(obs_by_name) + 1 <= len(entries) <= len(obs_by_name) + 1 + MAX_HIDDEN,
             "unexpected node count")
    by_name = {}
    for entry in entries:
        _require(type(entry) is dict and "name" in entry, "node must be an object with name")
        name = entry["name"]
        _require(type(name) is str and name in allowed_names, f"unknown node name: {name}")
        _require(name not in by_name, f"duplicate node name: {name}")
        expected_kind = "observed" if name in obs_by_name else "target" if name == "improve" else "hidden"
        opt = {"description"} if expected_kind == "hidden" else ()
        _keys(entry, {"name", "kind", "parents", "cpt"}, f"node {name}", optional=opt)
        _require(entry["kind"] == expected_kind, f"{name}: kind must be {expected_kind}")
        if "description" in entry:
            _require(type(entry["description"]) is str and len(entry["description"]) <= 300,
                     f"{name}: description must be string <= 300 chars")
        parents = entry["parents"]
        _require(type(parents) is list and len(parents) <= MAX_PARENTS, f"{name}: parent list invalid or exceeds {MAX_PARENTS}")
        _require(all(type(p) is str and p in allowed_names for p in parents), f"{name}: invalid parent name")
        _require(len(set(parents)) == len(parents) and parents == sorted(parents),
                 f"{name}: parents must be unique and lexicographically sorted")
        _require(name not in parents, f"{name}: self edge")
        by_name[name] = entry

    required_nodes = set(obs_by_name) | {"improve"}
    _require(required_nodes <= set(by_name), "every declared observed variable and improve must appear in nodes")
    for entry in entries:
        _require(set(entry["parents"]) <= set(by_name), f"{entry['name']}: parent refers to missing node")

    order = []
    pending = set(by_name)
    while pending:
        ready = sorted(n for n in pending if set(by_name[n]["parents"]) <= set(order))
        _require(bool(ready), "cyclic graph")
        order.extend(ready)
        pending.difference_update(ready)

    domains = {name: obs_by_name[name].states for name in obs_by_name}
    domains["improve"] = BINARY
    for h in HIDDEN_NAMES:
        domains[h] = BINARY

    nodes = []
    for name in sorted(by_name):
        entry = by_name[name]
        parents = tuple(entry["parents"])
        parent_domains = [domains[p] for p in parents]
        assignments = list(product(*parent_domains))
        expected_keys = {"|".join(values) for values in assignments}
        _keys(entry["cpt"], expected_keys, f"{name} CPT rows")
        states = domains[name]
        rows = []
        for assignment in assignments:
            probs = entry["cpt"]["|".join(assignment)]
            _keys(probs, states, f"{name} CPT states")
            values = tuple(_probability(probs[s]) for s in states)
            _require(sum(values) == 1, f"{name} CPT row {'|'.join(assignment)!r} must sum to exactly 1")
            rows.append((assignment, values))
        nodes.append(MsaNode(name, entry["kind"], parents, states, tuple(rows), entry.get("description", "")))

    canonical_obj = {
        "schema_version": 2,
        "task": expected_task,
        "observed_schema": [
            {"name": obs_by_name[n].name, "states": list(obs_by_name[n].states)}
            for n in sorted(obs_by_name)
        ],
        "nodes": [
            {"name": by_name[n]["name"], "kind": by_name[n]["kind"],
             "parents": by_name[n]["parents"], "cpt": by_name[n]["cpt"]}
            for n in sorted(by_name)
        ],
    }
    canon = _canonical(canonical_obj)
    return MsaNetwork(
        task=expected_task,
        observed_schema=tuple(obs_by_name[n] for n in sorted(obs_by_name)),
        nodes=tuple(nodes),
        topological_order=tuple(order),
        canonical_json=canon,
        spec_sha256=sha256(canon.encode()).hexdigest(),
        revision_note=revision_note,
    )


def check_observed_schema_preserved(initial_net, revised_net):
    """Ensure model revisions keep the exact observed variable names and state sets."""
    init_sig = [(v.name, v.states) for v in initial_net.observed_schema]
    rev_sig = [(v.name, v.states) for v in revised_net.observed_schema]
    _require(init_sig == rev_sig, "revision must preserve observed_schema variable names and states")


def infer_msa(network, evidence, *, include_assignments=False):
    obs_domains = {v.name: v.states for v in network.observed_schema}
    _keys(evidence, set(obs_domains), "evidence")
    for k, v in evidence.items():
        _require(type(v) is str and v in obs_domains[k], f"{k}: invalid rating value {v!r}")
    nodes = {node.name: node for node in network.nodes}
    free = [name for name in network.topological_order if name not in evidence]
    worlds = []
    for values in product(*(nodes[name].states for name in free)):
        world = dict(evidence)
        world.update(zip(free, values))
        weight = Fraction(1)
        factors = []
        for name in network.topological_order:
            node = nodes[name]
            row = dict(node.rows)[tuple(world[p] for p in node.parents)]
            factor = row[node.states.index(world[name])]
            weight *= factor
            if include_assignments:
                factors.append({"node": name, "probability_exact": str(factor)})
        worlds.append((world, weight, factors))
    mass = sum((w for _, w, _ in worlds), Fraction(0))
    _require(mass > 0, f"zero evidence mass for {evidence}: conditional probability is undefined")
    numerator = sum((w for world, w, _ in worlds if world["improve"] == "true"), Fraction(0))
    answer = numerator / mass
    result = {
        "evidence": dict(evidence),
        "evidence_mass_exact": str(mass),
        "improve_joint_mass_exact": str(numerator),
        "probability_exact": str(answer),
        "probability": float(answer),
        "assignment_count": len(worlds),
        "spec_sha256": network.spec_sha256,
    }
    if include_assignments:
        result["assignments"] = [
            {"values": world, "factors": factors, "joint_exact": str(weight), "posterior_weight_exact": str(weight / mass)}
            for world, weight, factors in worlds
        ]
    return result


def _bindings(bindings):
    _keys(bindings, {"model_id", "model_version", "provider", "tree_id", "stage", "attempt",
                     "fixture_only", "protocol_sha256", "evaluator_sha256", "source_sha256"}, "msa freeze bindings")
    for key in ("model_id", "model_version", "provider", "tree_id", "stage"):
        _require(type(bindings[key]) is str and 1 <= len(bindings[key]) <= 160, f"invalid {key}")
    _require(type(bindings["attempt"]) is int and 1 <= bindings["attempt"] <= 2, "invalid attempt")
    _require(type(bindings["fixture_only"]) is bool, "fixture_only must be boolean")
    for key in ("protocol_sha256", "evaluator_sha256", "source_sha256"):
        _require(type(bindings[key]) is str and re.fullmatch("[0-9a-f]{64}", bindings[key]) is not None, f"invalid {key}")


def freeze_msa_program(text, bindings, *, expected_task="leaf"):
    _bindings(bindings)
    network = parse_msa_spec(text, expected_task=expected_task)
    names = [v.name for v in network.observed_schema]
    domains = [v.states for v in network.observed_schema]
    grid = []
    for combo in product(*domains):
        ev = dict(zip(names, combo))
        grid.append(infer_msa(network, ev))
    total_mass = sum((Fraction(row["evidence_mass_exact"]) for row in grid), Fraction(0))
    _require(total_mass == 1, "joint evidence mass does not sum to 1")
    prior = sum((Fraction(row["improve_joint_mass_exact"]) for row in grid), Fraction(0))
    probs = [Fraction(row["probability_exact"]) for row in grid]
    edges = [f"{p}->{n.name}" for n in network.nodes for p in n.parents]
    hidden_info = {n.name: n.description for n in network.nodes if n.kind == "hidden"}
    return {
        "format_version": 2,
        "validator_version": VERSION,
        "task": expected_task,
        "bindings": dict(bindings),
        "raw_sha256": sha256(text.encode()).hexdigest(),
        "spec_sha256": network.spec_sha256,
        "observed_variables": [{"name": v.name, "states": list(v.states)} for v in network.observed_schema],
        "hidden_nodes": len(hidden_info),
        "hidden_descriptions": hidden_info,
        "edges": edges,
        "revision_note": network.revision_note,
        "evidence_grid_size": len(grid),
        "evidence_grid": grid,
        "joint_mass_exact": "1",
        "implied_prior_p_improve_exact": str(prior),
        "diagnostics": {
            "distinct_probabilities": len(set(probs)),
            "constant_forecast": len(set(probs)) == 1,
            "minimum_exact": str(min(probs)),
            "maximum_exact": str(max(probs)),
        },
    }


def verify_frozen_msa(text, receipt, expected_bindings, *, expected_task="leaf"):
    _require(type(receipt) is dict, "invalid MSA freeze receipt")
    expected = freeze_msa_program(text, expected_bindings, expected_task=expected_task)
    actual_json = json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":"))
    expected_json = json.dumps(expected, sort_keys=True, allow_nan=False, separators=(",", ":"))
    _require(actual_json == expected_json, "MSA freeze receipt or bindings mismatch")
    return parse_msa_spec(text, expected_task=expected_task)
