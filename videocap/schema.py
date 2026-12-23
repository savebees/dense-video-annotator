"""JSON Schema validation for final VideoCap records."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.resources import files
from typing import Any

import jsonschema


def load_schema() -> dict[str, Any]:
    resource = files("videocap.schemas").joinpath("videocap.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def validate_record(document: Mapping[str, Any]) -> None:
    jsonschema.Draft202012Validator(load_schema()).validate(dict(document))


def load_qa_schema() -> dict[str, Any]:
    resource = files("videocap.schemas").joinpath("videocap-qa.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def validate_qa_record(document: Mapping[str, Any]) -> None:
    jsonschema.Draft202012Validator(load_qa_schema()).validate(dict(document))


__all__ = ["load_qa_schema", "load_schema", "validate_qa_record", "validate_record"]
