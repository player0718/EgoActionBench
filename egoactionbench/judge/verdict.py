"""Structured Judge outputs and exact per-field credits."""

import re
from fractions import Fraction

from ..inputs import APPLICABLE, FIELDS, STATUSES, ContractError


def obj(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def enum(*values):
    return {"type": "string", "enum": list(values)}


def leaf_schema(item_id=None):
    properties = {
        "pred_claim": {"type": "string"},
        "pred_evidence": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "support_type": enum("explicit", "entailed", "absent", "negated", "unresolved"),
        "verdict": enum("match", "missing", "contradiction", "unverifiable"),
    }
    if item_id is not None:
        properties["reference_item_id"] = enum(item_id)
    properties["rule_id"] = {"type": "string"}
    properties["reason"] = {"type": "string"}
    required = [k for k in properties if k not in ("reason", "rule_id")]

    def branch(result, supports, needs_evidence):
        return obj(
            {
                **properties,
                "verdict": enum(result),
                "support_type": enum(*supports),
                "pred_evidence": {
                    **properties["pred_evidence"],
                    **({"minItems": 1} if needs_evidence else {"maxItems": 0}),
                },
            },
            required,
        )

    branches = [
        branch("match", ["explicit", "entailed"], True),
        branch("contradiction", ["explicit", "entailed", "negated"], True),
        obj(
            {**properties, "verdict": enum("unverifiable"), "support_type": enum("unresolved")},
            required,
        ),
    ]
    branches.append(branch("missing", ["absent"], False))
    return {"anyOf": branches}


def response_schema(gt: dict) -> dict:
    fields = {}
    for k in FIELDS:
        f = gt["facet"][k]
        if f["status"] not in STATUSES:
            raise ContractError(f"invalid facet status: {k}")
        if f["status"] not in APPLICABLE:
            fields[k] = obj({"verdict": enum("not_applicable")})
        elif k in ("objects", "tools") and f["status"] == "required":
            items = f["items"]
            fields[k] = obj(
                {
                    "item_judgments": {
                        "type": "array",
                        "minItems": len(items),
                        "maxItems": len(items),
                        "items": {"anyOf": [leaf_schema(i["item_id"]) for i in items]},
                    }
                }
            )
        else:
            fields[k] = leaf_schema()
    spans = {"type": "array", "items": {"type": "string", "minLength": 1}}
    common = {
        "target_action_evidence": spans,
        "extra_claims": {
            "type": "array",
            "items": obj(
                {
                    "category": enum("contradiction", "unverifiable", "outside_scope"),
                    "scope": enum("current_action", "other_action", "background"),
                    "field": {"anyOf": [enum(*FIELDS), {"type": "null"}]},
                    "pred_evidence": spans,
                    "reason": {"type": "string"},
                }
            ),
        },
        "reason": {"type": "string"},
    }
    action = obj(
        {
            **common,
            "target_action_evidence": {**spans, "minItems": 1},
            "field_judgments": obj(fields),
            "binding_checks": obj(
                {
                    k: enum("consistent", "contradicted", "unverifiable", "not_applicable")
                    for k in ("argument_roles", "motion_scope")
                }
            ),
        }
    )
    no_action = obj(
        {
            **common,
            "target_action_evidence": {**spans, "maxItems": 0},
            "extra_claims": {**common["extra_claims"], "maxItems": 0},
            "field_judgments": {"type": "null"},
            "binding_checks": {"type": "null"},
            "reason": {"type": "string", "minLength": 1},
        }
    )
    return {"anyOf": [action, no_action]}


def literal_spans(caption):
    """Lexical windows only: no action parsing, rewriting, timing, or semantic filtering."""
    tokens = list(re.finditer(r"[A-Za-z0-9_]+|[\u3400-\u9fff]|[^\s]", caption))
    spans = {caption}
    for i, token in enumerate(tokens):
        for end in tokens[i : i + 8]:
            spans.add(caption[token.start() : end.end()])
    return sorted(s for s in spans if s.strip())


def check_schema(value, schema, path="verdict"):
    """Validate the small JSON-schema subset generated above, without new deps."""
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                check_schema(value, branch, path)
                return
            except ContractError:
                pass
        raise ContractError(f"{path}: no schema alternative matches")
    kind = schema["type"]
    if not {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "null": value is None,
    }[kind]:
        raise ContractError(f"{path}: expected {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ContractError(f"{path}: unknown enum value")
    if kind == "object":
        if set(value) - set(schema["properties"]) or set(schema["required"]) - set(value):
            raise ContractError(f"{path}: unexpected/missing keys")
        for key, child in value.items():
            check_schema(child, schema["properties"][key], f"{path}.{key}")
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", float("inf")):
            raise ContractError(f"{path}: incorrect item count")
        for i, child in enumerate(value):
            check_schema(child, schema["items"], f"{path}[{i}]")
    elif kind == "string" and len(value) < schema.get("minLength", 0):
        raise ContractError(f"{path}: empty string")


def deterministic_zero_reason(caption):
    """Recognize whole-caption placeholders only; never search action keywords."""
    if not isinstance(caption, str) or not caption.strip():
        return "invalid_caption"
    normalized = " ".join(caption.strip().rstrip(".!?。！？").split()).casefold()
    if normalized in {
        "invisible",
        "not visible",
        "idle",
        "no bimanual coordination",
        "no_action",
        "no action",
    }:
        return "pure_placeholder"
    return None


def field_credits(gt, caption, verdict):
    check_schema(verdict, response_schema(gt))
    if any(not s.strip() or s not in caption for s in verdict["target_action_evidence"]):
        raise ContractError("target action evidence is not a verbatim Pred substring")
    if not verdict["target_action_evidence"]:
        if not verdict["reason"].strip():
            raise ContractError("no action evidence requires a reason")
        return {k: Fraction() for k in FIELDS if gt["facet"][k]["status"] in APPLICABLE}
    if deterministic_zero_reason(caption):
        return {k: Fraction() for k in FIELDS if gt["facet"][k]["status"] in APPLICABLE}
    return validate_fields(gt, caption, verdict)


def validate_fields(gt, caption, verdict):
    def evidence(spans):
        if any(not span.strip() or span not in caption for span in spans):
            raise ContractError("judge evidence is not a verbatim Pred substring")

    for claim in verdict["extra_claims"]:
        evidence(claim["pred_evidence"])
    credits = {k: Fraction() for k in FIELDS if gt["facet"][k]["status"] in APPLICABLE}

    def credit(leaf):
        evidence(leaf["pred_evidence"])
        support, result = leaf["support_type"], leaf["verdict"]
        if support == "unresolved" or result == "unverifiable":
            raise ContractError("required judge verdict is unresolved")
        if support in ("explicit", "entailed", "negated") and not leaf["pred_evidence"]:
            raise ContractError("asserted/entailed claim requires evidence")
        if support == "absent" and leaf["pred_evidence"]:
            raise ContractError("absent claim cannot have positive evidence")
        if result == "match" and support not in ("explicit", "entailed"):
            raise ContractError("match lacks positive support")
        if result == "missing" and support != "absent":
            raise ContractError("missing must use absent support")
        if result == "contradiction" and support not in ("explicit", "entailed", "negated"):
            raise ContractError("contradiction requires supported conflicting evidence")
        return Fraction(result == "match")

    for k in credits:
        ref, field = gt["facet"][k], verdict["field_judgments"][k]
        if k in ("objects", "tools") and ref["status"] == "required":
            items = field["item_judgments"]
            if sorted(i["reference_item_id"] for i in items) != sorted(
                i["item_id"] for i in ref["items"]
            ):
                raise ContractError("reference items must each be judged exactly once")
            credits[k] = sum((credit(i) for i in items), Fraction()) / len(items)
        else:
            credits[k] = credit(field)
    binding = verdict["binding_checks"]
    if "unverifiable" in binding.values():
        raise ContractError("unresolved action binding")
    if binding["motion_scope"] == "contradicted" and credits.get("motion") == 1:
        raise ContractError("motion match conflicts with motion_scope")
    role_credits = [credits[k] for k in ("objects", "tools") if k in credits]
    if (
        binding["argument_roles"] == "contradicted"
        and role_credits
        and all(c == 1 for c in role_credits)
    ):
        raise ContractError("all roles match but argument_roles contradicts")
    for claim in verdict["extra_claims"]:
        if (
            claim["category"] == "contradiction"
            and claim["scope"] == "current_action"
            and credits.get(claim["field"]) == 1
        ):
            raise ContractError("current-action contradiction conflicts with field match")
    return credits
