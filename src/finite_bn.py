"""Trusted finite Bayesian-network interpreter. Authored input is data, never code.

Language v1: two ternary observations, a binary target, at most three hidden
binary variables, any DAG with <=3 parents per node, and complete rational CPTs.
Only the caller performs I/O. This module has no filesystem/network operations.
"""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import re


VERSION = "finite-bn-json/1"
MAX_BYTES = 65536
MAX_DEPTH = 8
MAX_HIDDEN = 3
MAX_PARENTS = 3
MAX_DECIMALS = 12
RATINGS = ("low", "medium", "high")
BINARY = ("false", "true")
OBSERVED = ("execution_risk", "plausibility")
NAMES = frozenset((*OBSERVED, "improve", "h0", "h1", "h2"))


class SpecError(ValueError):
    """The input does not belong to the bounded language or cannot be frozen."""


def _require(condition, message):
    if not condition:
        raise SpecError(message)


def _keys(value, expected, where):
    _require(type(value) is dict and set(value) == set(expected), f"{where}: unexpected or missing keys")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON object key")
        result[key] = value
    return result


def _integer(token):
    _require(token in ("0", "1"), "only integer literals 0 and 1 are allowed")
    return int(token)


def _decimal(token):
    _require(re.fullmatch(r"(?:0|1)\.[0-9]{1,12}", token) is not None, "use nonnegative plain decimals with at most 12 decimal places; no exponents")
    return Decimal(token)


def _constant(token):
    raise SpecError(f"non-JSON numeric constant: {token}")


def _bounded_json(text):
    _require(type(text) is str, "specification must be UTF-8 JSON text")
    _require(len(text) <= MAX_BYTES, "specification exceeds byte limit")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise SpecError("specification is not valid UTF-8 text") from exc
    _require(size <= MAX_BYTES, "specification exceeds byte limit")
    # Bound parser nesting before JSON decoding, respecting quoted delimiters.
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
        raise SpecError("malformed JSON") from exc


def _canonical(value):
    """Deterministic JSON; retain decimal meaning without binary float rounding."""
    if type(value) is dict:
        return "{" + ",".join(json.dumps(k) + ":" + _canonical(value[k]) for k in sorted(value)) + "}"
    if type(value) is list:
        return "[" + ",".join(_canonical(v) for v in value) + "]"
    if type(value) is Decimal:
        text = format(value, "f").rstrip("0").rstrip(".")
        return text or "0"
    if type(value) in (str, int):
        return json.dumps(value, ensure_ascii=True, allow_nan=False)
    raise SpecError("unsupported value in canonical specification")


def _probability(value):
    _require(type(value) in (int, Decimal), "CPT probabilities must be JSON numbers, not booleans or strings")
    number = Fraction(value)
    _require(0 <= number <= 1, "CPT probability is outside [0,1]")
    return number


@dataclass(frozen=True)
class Node:
    name: str
    kind: str
    parents: tuple
    # Immutable pairs: (parent-state tuple, child probability tuple).
    rows: tuple

    @property
    def states(self):
        return RATINGS if self.kind == "observed" else BINARY


@dataclass(frozen=True)
class Network:
    nodes: tuple
    topological_order: tuple
    canonical_json: str
    spec_sha256: str


def parse_spec(text):
    raw = _bounded_json(text)
    _keys(raw, {"schema_version", "task", "nodes"}, "spec")
    _require(type(raw["schema_version"]) is int and raw["schema_version"] == 1, "unsupported schema version")
    _require(raw["task"] == "spooky", "task must be spooky")
    entries = raw["nodes"]
    _require(type(entries) is list and 3 <= len(entries) <= 3 + MAX_HIDDEN, "expected 3 to 6 nodes")
    by_name = {}
    for entry in entries:
        _keys(entry, {"name", "kind", "parents", "cpt"}, "node")
        name = entry["name"]
        _require(type(name) is str and name in NAMES, "unknown node name")
        _require(name not in by_name, "duplicate node name")
        kind = "observed" if name in OBSERVED else "target" if name == "improve" else "hidden"
        _require(entry["kind"] == kind, "node kind does not match its reserved name")
        parents = entry["parents"]
        _require(type(parents) is list and len(parents) <= MAX_PARENTS, "invalid parent list or parent cap exceeded")
        _require(all(type(p) is str and p in NAMES for p in parents), "invalid parent name")
        _require(len(set(parents)) == len(parents) and parents == sorted(parents), "parents must be unique and lexicographically ordered")
        _require(name not in parents, "self edge")
        by_name[name] = entry
    _require(set(OBSERVED) | {"improve"} <= set(by_name), "both observed ratings and improve target are required")
    for entry in entries:
        _require(set(entry["parents"]) <= set(by_name), "parent refers to missing node")

    # Deterministic topological sort permits arbitrary DAG directions, including
    # target -> rating, rating -> target, and dependencies between the ratings.
    order = []
    pending = set(by_name)
    while pending:
        ready = sorted(n for n in pending if set(by_name[n]["parents"]) <= set(order))
        _require(bool(ready), "cyclic graph")
        order.extend(ready)
        pending.difference_update(ready)

    nodes = []
    for name in sorted(by_name):
        entry = by_name[name]
        parents = tuple(entry["parents"])
        parent_domains = [RATINGS if p in OBSERVED else BINARY for p in parents]
        assignments = list(product(*parent_domains))
        expected_keys = {"|".join(values) for values in assignments}
        _keys(entry["cpt"], expected_keys, f"{name} CPT rows")
        states = RATINGS if name in OBSERVED else BINARY
        rows = []
        for assignment in assignments:
            probabilities = entry["cpt"]["|".join(assignment)]
            _keys(probabilities, states, f"{name} CPT states")
            values = tuple(_probability(probabilities[state]) for state in states)
            _require(sum(values) == 1, f"{name} CPT row must sum to exactly one")
            rows.append((assignment, values))
        nodes.append(Node(name, entry["kind"], parents, tuple(rows)))
    # Node and object ordering and trailing decimal zeros have no semantic effect.
    raw["nodes"] = [by_name[name] for name in sorted(by_name)]
    canonical = _canonical(raw)
    return Network(tuple(nodes), tuple(order), canonical, sha256(canonical.encode()).hexdigest())


def infer(network, evidence, *, include_assignments=False):
    _keys(evidence, OBSERVED, "evidence")
    _require(all(type(v) is str and v in RATINGS for v in evidence.values()), "rating must be low, medium, or high")
    nodes = {node.name: node for node in network.nodes}
    free = [name for name in network.topological_order if name not in evidence]
    worlds = []
    for values in product(*(nodes[name].states for name in free)):
        world = dict(evidence)
        world.update(zip(free, values))
        factors = []
        weight = Fraction(1)
        for name in network.topological_order:
            node = nodes[name]
            row = dict(node.rows)[tuple(world[p] for p in node.parents)]
            factor = row[node.states.index(world[name])]
            weight *= factor
            factors.append({"node": name, "probability_exact": str(factor)})
        worlds.append((world, weight, factors))
    mass = sum((weight for _, weight, _ in worlds), Fraction(0))
    _require(mass > 0, "zero evidence mass: conditional probability is undefined")
    numerator = sum((weight for world, weight, _ in worlds if world["improve"] == "true"), Fraction(0))
    answer = numerator / mass
    result = {
        "evidence": dict(evidence), "evidence_mass_exact": str(mass),
        "improve_joint_mass_exact": str(numerator), "probability_exact": str(answer),
        "probability": float(answer), "assignment_count": len(worlds),
        "spec_sha256": network.spec_sha256,
    }
    if include_assignments:
        result["assignments"] = [
            {"values": world, "factors": factors, "joint_exact": str(weight),
             "posterior_weight_exact": str(weight / mass)}
            for world, weight, factors in worlds
        ]
    return result


def _bindings(bindings):
    _keys(bindings, {"model_id", "model_version", "provider", "authorship_attempt", "fixture_only",
                     "rubric_sha256", "protocol_sha256", "evaluator_sha256", "source_sha256"}, "freeze bindings")
    for key in ("model_id", "model_version", "provider"):
        _require(type(bindings[key]) is str and 1 <= len(bindings[key]) <= 160, f"invalid {key}")
    _require(type(bindings["authorship_attempt"]) is int and 1 <= bindings["authorship_attempt"] <= 2, "invalid authorship attempt")
    _require(type(bindings["fixture_only"]) is bool, "fixture flag must be Boolean")
    for key in ("rubric_sha256", "protocol_sha256", "evaluator_sha256", "source_sha256"):
        _require(type(bindings[key]) is str and re.fullmatch("[0-9a-f]{64}", bindings[key]) is not None, "invalid checksum binding")


def freeze_program(text, bindings):
    """Check all nine evidence pairs and return a content-bound freeze receipt."""
    _bindings(bindings)
    network = parse_spec(text)
    grid = [infer(network, {"plausibility": p, "execution_risk": r}) for p, r in product(RATINGS, repeat=2)]
    _require(sum(Fraction(row["evidence_mass_exact"]) for row in grid) == 1, "joint mass does not sum to one")
    probabilities = [Fraction(row["probability_exact"]) for row in grid]
    return {
        "format_version": 1, "validator_version": VERSION, "task": "spooky",
        "bindings": dict(bindings), "raw_sha256": sha256(text.encode()).hexdigest(),
        "spec_sha256": network.spec_sha256, "evidence_grid": grid,
        "joint_mass_exact": "1", "hidden_nodes": len(network.nodes) - 3,
        "diagnostics": {"distinct_probabilities": len(set(probabilities)),
                        "constant_forecast": len(set(probabilities)) == 1,
                        "minimum_exact": str(min(probabilities)), "maximum_exact": str(max(probabilities))},
    }


def verify_frozen(text, receipt, expected_bindings):
    """Revalidate instead of trusting a mutable 'validated' flag or cached number."""
    _require(type(receipt) is dict, "invalid freeze receipt")
    expected = freeze_program(text, expected_bindings)
    try:
        actual_json = json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":"))
        expected_json = json.dumps(expected, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        raise SpecError("invalid freeze receipt values") from exc
    _require(actual_json == expected_json, "freeze receipt, model/version, or program checksum mismatch")
    return parse_spec(text)


def fixed_baseline_spec(config_text):
    """Trusted adapter of the preserved toy baseline; no model-supplied logic."""
    config = json.loads(config_text, parse_float=Decimal)
    def binary(probability):
        p = Decimal(str(probability))
        return {"false": Decimal(1) - p, "true": p}
    def node(name, kind, parents, cpt):
        return {"name": name, "kind": kind, "parents": parents, "cpt": cpt}
    p = config["improvement_probability"]
    raw = {"schema_version": 1, "task": "spooky", "nodes": [
        node("h0", "hidden", [], {"": binary(config["priors"]["sound"])}),
        node("h1", "hidden", [], {"": binary(config["priors"]["execution_ok"])}),
        node("plausibility", "observed", ["h0"], {
            "false": config["plausibility_likelihood"]["unsound"], "true": config["plausibility_likelihood"]["sound"]}),
        node("execution_risk", "observed", ["h1"], {
            "false": config["execution_risk_likelihood"]["execution_problem"], "true": config["execution_risk_likelihood"]["execution_ok"]}),
        node("improve", "target", ["h0", "h1"], {
            "false|false": binary(p["unsound_and_execution_problem"]),
            "false|true": binary(p["unsound_and_execution_ok"]),
            "true|false": binary(p["sound_and_execution_problem"]),
            "true|true": binary(p["sound_and_execution_ok"])}),
    ]}
    return parse_spec(_canonical(raw)).canonical_json
