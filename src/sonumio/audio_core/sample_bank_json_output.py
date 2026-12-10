"""Optional atomic JSON publication for local sample-bank authoring tools.

Output is canonical UTF-8 JSON. By default no file is created. A caller
choosing an output path receives a checksum receipt instead of the full
document on stdout. Inputs may not be replaced, even with --overwrite.
This is a trusted-local-path workflow, not a hostile filesystem sandbox.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from .sample_bank_archive import _publish
from .sample_bank_project import _distinct
from .sample_bank_sequence import SequenceError, SequenceLimitError
from .sample_bank_sequence_io import (
    MAX_JSON_BYTES, _bad_constant, _check_nesting, _pairs,
    _parse_float, _parse_int, canonical_bytes, validate_digest,
)


def add_json_output(parser):
    parser.add_argument("--output-json", type=Path,
                        help="Atomically write JSON to a distinct local .json file")
    parser.add_argument("--expected-output-sha256",
                        help="Pin exact canonical output bytes")
    parser.add_argument("--overwrite", action="store_true",
                        help="Explicitly replace an existing output JSON file")
    parser.add_argument("--create-parent", action="store_true",
                        help="Create missing output directories")


def _check_bytes(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_JSON_BYTES:
        raise SequenceLimitError("JSON output exceeds document byte budget")
    _check_nesting(raw)
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                         parse_constant=_bad_constant, parse_int=_parse_int,
                         parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Invalid JSON output document") from exc
    if type(obj) is not dict or raw != canonical_bytes(obj):
        raise SequenceError("JSON output must be a canonical object")


def publish_json_document(raw: bytes, destination, *, inputs=(),
                          expected_sha256=None, overwrite=False, create_parent=False):
    if type(overwrite) is not bool or type(create_parent) is not bool:
        raise SequenceError("Invalid JSON publication flags")
    if expected_sha256 is not None:
        validate_digest(expected_sha256)
    _check_bytes(raw)
    target = Path(destination)
    if target.suffix.lower() != ".json":
        raise SequenceError("Document output must end in .json")
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and expected_sha256 != digest:
        raise SequenceError("Output JSON SHA-256 mismatch")
    _distinct(target, tuple(Path(path) for path in inputs))
    _publish(raw, target, digest, overwrite=overwrite, create_parent=create_parent)
    body = {
        "schema": "sonumio-sample-bank-json-publication-v1",
        "document_sha256": digest,
        "document_bytes": len(raw),
        "document_schema": json.loads(raw).get("schema"),
        "published": True,
    }
    return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def finish_json_output(args, raw, *, inputs=()):
    """Return original stdout bytes or a verified file-publication receipt."""
    expected = args.expected_output_sha256
    if expected is not None and sha256(raw).hexdigest() != validate_digest(expected):
        raise SequenceError("Output JSON SHA-256 mismatch")
    if args.output_json is None:
        if args.overwrite or args.create_parent:
            raise SequenceError("JSON publication flags require --output-json")
        return raw
    report = publish_json_document(
        raw, args.output_json, inputs=inputs, expected_sha256=expected,
        overwrite=args.overwrite, create_parent=args.create_parent,
    )
    return canonical_bytes(report)
