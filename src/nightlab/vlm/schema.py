"""A small JSON-schema validator for the subset the VLM prompts use.

Supported: `type` (object, array, string, integer, number, boolean), `enum`, `minimum`,
`maximum`, `minLength`, `maxLength`, `minItems`, `maxItems`, `properties`, `required`,
`additionalProperties: false` and `items`. Anything else in a schema is ignored.
"""

import math
from typing import Any

#: Kinds of a violation: the value has the wrong shape, or a value outside what is allowed.
STRUCTURE = "invalid_json"
RANGE = "out_of_range"


def _type_ok(kind: str, value: Any) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return True


def validate_detailed(
    schema: dict[str, Any], value: Any, path: str = "answer"
) -> list[tuple[str, str]]:
    """Violations as (kind, message) pairs; empty if `value` fits `schema`."""
    problems: list[tuple[str, str]] = []
    kind = schema.get("type")
    if isinstance(kind, str) and not _type_ok(kind, value):
        return [(STRUCTURE, f"{path} must be of type {kind}")]
    if isinstance(value, float) and not math.isfinite(value):
        return [(STRUCTURE, f"{path} is not a finite number")]
    if "enum" in schema and value not in schema["enum"]:
        problems.append((RANGE, f"{path} must be one of {schema['enum']}"))
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append((RANGE, f"{path} is {value}, below the minimum {schema['minimum']}"))
        if "maximum" in schema and value > schema["maximum"]:
            problems.append((RANGE, f"{path} is {value}, above the maximum {schema['maximum']}"))
    if isinstance(value, str):
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            problems.append((RANGE, f"{path} is longer than {schema['maxLength']} characters"))
        if "minLength" in schema and len(value) < schema["minLength"]:
            problems.append((RANGE, f"{path} is shorter than {schema['minLength']} characters"))
    if isinstance(value, list):
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append((RANGE, f"{path} has more than {schema['maxItems']} items"))
        if "minItems" in schema and len(value) < schema["minItems"]:
            problems.append((RANGE, f"{path} has fewer than {schema['minItems']} items"))
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                problems.extend(validate_detailed(item_schema, item, f"{path}[{index}]"))
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                problems.append((STRUCTURE, f"{path}.{name} is missing"))
        for name, item in value.items():
            if name in properties:
                problems.extend(validate_detailed(properties[name], item, f"{path}.{name}"))
            elif schema.get("additionalProperties") is False:
                problems.append((STRUCTURE, f"{path}.{name} is not allowed"))
    return problems


def validate_schema(schema: dict[str, Any], value: Any) -> list[str]:
    """Violation messages (empty if `value` fits `schema`)."""
    return [message for _, message in validate_detailed(schema, value)]
