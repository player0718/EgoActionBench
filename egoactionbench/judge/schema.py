"""Prepare the reference-specific JSON schema for structured decoding."""

from .verdict import literal_spans, response_schema


def decision_first_schema(value):
    """Preserve JSON-schema meaning while generating decisions before evidence.

    Structured decoders can follow property order. Emitting positive evidence
    before choosing 'missing' can prematurely rule out the missing branch.
    """
    if isinstance(value, list):
        return [decision_first_schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: decision_first_schema(v) for k, v in value.items()}
    if "properties" in result:
        props = result["properties"]
        order = (
            "verdict",
            "support_type",
            "reference_item_id",
            "pred_claim",
            "pred_evidence",
            "target_action_evidence",
            "field_judgments",
            "verb",
            "objects",
            "tools",
            "motion",
            "binding_checks",
            "extra_claims",
            "rule_id",
            "reason",
        )
        result["properties"] = {
            k: props[k] for k in (*order, *(k for k in props if k not in order)) if k in props
        }
    return result


def present_schema(schema):
    """Generate a field-specific reason before its evidence and decision."""

    def visit(value, field):
        support_first = field in ("verb", "motion")
        if isinstance(value, list):
            for child in value:
                visit(child, field)
        elif isinstance(value, dict):
            props = value.get("properties", {})
            if "verdict" in props and "reason" in props:
                props["reason"]["description"] = {
                    "verb": "State the expressed operation, then compare only the required verb.",
                    "objects": "State the prediction noun category and role, then compare the required category and role.",
                    "tools": "State actual instrument use, then compare its category and part.",
                    "motion": "State the current expressed motion, then compare the required motion.",
                }[field]
                first = ["reason", "support_type"] if support_first else ["reason"]
                value["properties"] = {
                    **{k: props[k] for k in first},
                    **{k: v for k, v in props.items() if k not in first},
                }
                value["required"] = list(dict.fromkeys(["reason", *value.get("required", [])]))
            for child in value.values():
                visit(child, field)

    for branch in schema["anyOf"]:
        props = branch["properties"]
        branch["properties"] = {
            "reason": props["reason"],
            **{k: v for k, v in props.items() if k != "reason"},
        }
        branch["required"] = list(dict.fromkeys(["reason", *branch.get("required", [])]))
        fields = branch["properties"]["field_judgments"].get("properties", {})
        for field in ("verb", "objects", "tools", "motion"):
            if field in fields:
                visit(fields[field], field)
    return schema


def request_schema(reference, caption):
    schema = response_schema(reference)

    def constrain_evidence(value):
        if isinstance(value, list):
            for child in value:
                constrain_evidence(child)
        elif isinstance(value, dict):
            for key, child in value.get("properties", {}).items():
                if key in ("pred_evidence", "target_action_evidence"):
                    child["items"] = {"$ref": "#/$defs/raw_span"}
            for child in value.values():
                constrain_evidence(child)

    constrain_evidence(schema)
    schema["$defs"] = {"raw_span": {"type": "string", "enum": literal_spans(caption)}}
    return present_schema(decision_first_schema(schema))
