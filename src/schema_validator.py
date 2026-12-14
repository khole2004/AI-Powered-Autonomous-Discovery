"""
Module 4 - minimal JSON Schema validator (no third-party dependency).

Module 4's provisional output schemas (`src/critic/schemas/*.json` and
`src/schemas/*.json`) are written in JSON Schema draft 2020-12. The project
does not depend on the `jsonschema` package, so this file implements the
SUBSET of keywords those schemas use:

    type, enum, const, required, properties, additionalProperties,
    items, minItems, maxItems, minimum, maximum, minLength,
    anyOf, $ref (local "#/..." only), format "date-time"

plus annotation keywords that do not constrain anything ($schema, $id,
title, description, $defs, $comment, examples, default).

Safety rule: a schema that uses ANY other keyword is rejected with
`UnsupportedSchemaError` instead of being silently half-checked. If the
`jsonschema` package happens to be installed, `validate(..., use_jsonschema=True)`
cross-checks with it as well.

Usage
-----
    from schema_validator import validate, load_schema, is_valid
    errors = validate(instance, load_schema("src/critic/schemas/module4_critic_report_schema.json"))
    if errors: ...                 # list of "path: message" strings

Command line:
    python src/schema_validator.py SCHEMA.json INSTANCE.json [INSTANCE.json ...]
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ANNOTATION_KEYWORDS = {"$schema", "$id", "title", "description", "$defs",
                       "$comment", "examples", "default"}
VALIDATION_KEYWORDS = {"type", "enum", "const", "required", "properties",
                       "additionalProperties", "items", "minItems", "maxItems",
                       "minimum", "maximum", "minLength", "anyOf", "$ref",
                       "format"}
SUPPORTED_KEYWORDS = ANNOTATION_KEYWORDS | VALIDATION_KEYWORDS


class UnsupportedSchemaError(ValueError):
    """The schema uses a keyword this minimal validator does not implement."""


def load_schema(path) -> dict:
    """Read a JSON schema file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _type_matches(value: Any, type_name: str) -> bool:
    if type_name == "null":
        return value is None
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (
            isinstance(value, float) and value.is_integer())
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "object":
        return isinstance(value, dict)
    raise UnsupportedSchemaError(f"Unknown JSON type '{type_name}'.")


def _json_equal(a: Any, b: Any) -> bool:
    """Equality where True != 1 (JSON booleans are not numbers)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _resolve_ref(ref: str, root: dict) -> dict:
    if not ref.startswith("#/"):
        raise UnsupportedSchemaError(f"Only local $ref values are supported, got {ref!r}.")
    node: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise UnsupportedSchemaError(f"Unresolvable $ref {ref!r}.")
        node = node[part]
    return node


def _check(value: Any, schema: Any, root: dict, path: str, errors: list[str]) -> None:
    if schema is True or schema == {}:
        return
    if schema is False:
        errors.append(f"{path}: no value is allowed here")
        return
    if not isinstance(schema, dict):
        raise UnsupportedSchemaError(f"Schema at {path} must be an object or boolean.")

    unknown = set(schema) - SUPPORTED_KEYWORDS
    if unknown:
        raise UnsupportedSchemaError(
            f"Schema at {path} uses unsupported keyword(s) {sorted(unknown)}; "
            "extend schema_validator.py rather than ignoring them.")

    if "$ref" in schema:
        _check(value, _resolve_ref(schema["$ref"], root), root, path, errors)

    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_matches(value, t) for t in types):
            errors.append(f"{path}: expected type {types}, got {type(value).__name__} ({value!r:.60})")
            return

    if "const" in schema and not _json_equal(value, schema["const"]):
        errors.append(f"{path}: must equal {schema['const']!r}, got {value!r:.60}")
    if "enum" in schema and not any(_json_equal(value, option) for option in schema["enum"]):
        errors.append(f"{path}: {value!r:.60} is not one of {schema['enum']}")

    if "anyOf" in schema:
        if not any(not _collect(value, option, root, path) for option in schema["anyOf"]):
            errors.append(f"{path}: does not match any allowed alternative")

    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if is_number and "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{path}: {value} is below the minimum {schema['minimum']}")
    if is_number and "maximum" in schema and value > schema["maximum"]:
        errors.append(f"{path}: {value} is above the maximum {schema['maximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string shorter than {schema['minLength']}")
        if schema.get("format") == "date-time":
            try:
                datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                errors.append(f"{path}: {value!r} is not an ISO 8601 date-time")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for index, item in enumerate(value):
                _check(item, schema["items"], root, f"{path}[{index}]", errors)

    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field '{key}'")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                _check(item, properties[key], root, f"{path}.{key}", errors)
            elif "additionalProperties" in schema:
                extra = schema["additionalProperties"]
                if extra is False:
                    errors.append(f"{path}: unexpected field '{key}'")
                elif extra is not True:
                    _check(item, extra, root, f"{path}.{key}", errors)


def _collect(value: Any, schema: Any, root: dict, path: str) -> list[str]:
    errors: list[str] = []
    _check(value, schema, root, path, errors)
    return errors


def validate(instance: Any, schema: dict, use_jsonschema: bool = False) -> list[str]:
    """
    Validate `instance` against `schema`. Returns a list of error strings
    (empty = valid). Raises UnsupportedSchemaError for schema keywords this
    validator cannot enforce.

    With `use_jsonschema=True` and the `jsonschema` package installed, its
    Draft 2020-12 validator's errors are added too (cross-check).
    """
    errors = _collect(instance, schema, schema, "$")
    if use_jsonschema:
        try:
            import jsonschema  # type: ignore[import-not-found]
        except ImportError:
            return errors
        validator = jsonschema.Draft202012Validator(schema)
        errors += [f"[jsonschema] {'/'.join(map(str, e.path)) or '$'}: {e.message}"
                   for e in validator.iter_errors(instance)]
    return errors


def is_valid(instance: Any, schema: dict) -> bool:
    """True when `validate` finds no errors."""
    return not validate(instance, schema)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print("usage: python src/schema_validator.py SCHEMA.json INSTANCE.json [...]")
        return 2
    schema = load_schema(argv[0])
    exit_code = 0
    for name in argv[1:]:
        errors = validate(json.loads(Path(name).read_text(encoding="utf-8")), schema)
        print(f"{'VALID  ' if not errors else 'INVALID'} {name}")
        for error in errors:
            print(f"    {error}")
        exit_code |= bool(errors)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
