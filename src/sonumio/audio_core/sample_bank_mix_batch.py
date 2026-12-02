"""Atomic, bounded alternate mixes from one verified rendered-stem archive.

A batch embeds a canonical base mix and ordered, digest-guarded edits.
All variant graphs and their aggregate processing costs are checked
before any mix is rendered. Output is an indivisible in-memory result;
quality-gate failures do not return partial results or publish files.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from .hashing import digest_audio
from .sample_bank_mix_analysis import _correlation, _rms
from .sample_bank_mix_edit import MixEdit, apply_mix_edit, encode_mix_edit, parse_mix_edit
from .sample_bank_mixer import MixPlan, compile_mix
from .sample_bank_mixer_io import encode_mix_plan, mix_plan_sha256, parse_mix_plan
from .sample_bank_mixer_wav import LoadedMixProject, _render_mix_project
from .sample_bank_project import MAX_OUTPUT_WAV_BYTES
from .sample_bank_stem_archive import VerifiedStemArchive
from .sample_bank_sequence import (
    SequenceError, SequenceLimitError, bounded_tuple, identifier, number,
)
from .sample_bank_sequence_io import (
    _array, _bad_constant, _check_nesting, _object, _pairs, _parse_int, _parse_float,
    canonical_bytes, validate_digest,
)
from .waveio import decode_wav_bytes

SCHEMA = "sonumio-sample-bank-mix-batch-v1"
BASELINE = "baseline"
MAX_VARIANTS = 8
MAX_BATCH_JSON_BYTES = 1024 * 1024
MAX_BATCH_WAV_BYTES = 32 * 1024 * 1024
MAX_BATCH_SAMPLE_WORK = 64_000_000
MAX_BATCH_AUTOMATION_WORK = 45_000_000
MAX_BATCH_ITERATIVE_WORK = 4_000_000
MAX_BATCH_COMPARISON_WORK = 16_000_000


@dataclass(frozen=True, slots=True)
class MixQualityGate:
    """Explicit sample-domain limits applied before integer PCM encoding."""

    max_peak: float = 1.0
    min_rms: float = 0.0
    max_rms: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "max_peak", number(self.max_peak, "maximum peak", .001, 1))
        object.__setattr__(self, "min_rms", number(self.min_rms, "minimum RMS", 0, 1))
        object.__setattr__(self, "max_rms", number(self.max_rms, "maximum RMS", 0, 1))
        if self.min_rms > self.max_rms:
            raise SequenceError("Minimum RMS exceeds maximum RMS")

    def record(self):
        return {"max_peak": self.max_peak, "min_rms": self.min_rms,
                "max_rms": self.max_rms}

    def check(self, name, receipt):
        self.check_render(name, receipt["render"])

    def check_render(self, name, stats):
        """Validate the unquantized render receipt before WAV encoding."""
        if stats["output_peak"] > self.max_peak:
            raise SequenceError(f"Mix {name} failed sample peak quality gate")
        if not self.min_rms <= stats["output_rms"] <= self.max_rms:
            raise SequenceError(f"Mix {name} failed RMS quality gate")


@dataclass(frozen=True, slots=True)
class MixVariant:
    id: str
    edit: MixEdit
    quality: MixQualityGate = MixQualityGate()
    expected_mix_sha256: str | None = None
    expected_wav_sha256: str | None = None

    def __post_init__(self):
        identifier(self.id, "mix variant ID")
        if self.id == BASELINE:
            raise SequenceError("Baseline is a reserved variant ID")
        if type(self.edit) is not MixEdit:
            raise SequenceError("Expected immutable mixer edit")
        if type(self.quality) is not MixQualityGate:
            raise SequenceError("Expected mix quality gate")
        for value in (self.expected_mix_sha256, self.expected_wav_sha256):
            if value is not None:
                validate_digest(value)


@dataclass(frozen=True, slots=True)
class MixBatch:
    base: MixPlan
    variants: tuple[MixVariant, ...]
    baseline_quality: MixQualityGate = MixQualityGate()
    expected_baseline_wav_sha256: str | None = None

    def __post_init__(self):
        if type(self.base) is not MixPlan or self.base.archive_sha256 is None:
            raise SequenceError("Batch requires an archive-pinned base mix")
        bounded_tuple(self.variants, MixVariant, "mix variants", 1, MAX_VARIANTS)
        if len({item.id for item in self.variants}) != len(self.variants):
            raise SequenceError("Duplicate mix variant ID")
        if type(self.baseline_quality) is not MixQualityGate:
            raise SequenceError("Expected baseline quality gate")
        if self.expected_baseline_wav_sha256 is not None:
            validate_digest(self.expected_baseline_wav_sha256)
        base = mix_plan_sha256(self.base)
        if any(variant.edit.base_mix_sha256 != base for variant in self.variants):
            raise SequenceError("Variant edit must reference the batch base mix")


def batch_record(batch):
    if type(batch) is not MixBatch:
        raise SequenceError("Expected mix batch")
    return {
        "schema": SCHEMA,
        "base": json.loads(encode_mix_plan(batch.base)),
        "baseline_quality": batch.baseline_quality.record(),
        "expected_baseline_wav_sha256": batch.expected_baseline_wav_sha256,
        "variants": [{
            "id": variant.id,
            "edit": json.loads(encode_mix_edit(variant.edit)),
            "quality": variant.quality.record(),
            "expected_mix_sha256": variant.expected_mix_sha256,
            "expected_wav_sha256": variant.expected_wav_sha256,
        } for variant in sorted(batch.variants, key=lambda variant: variant.id)],
    }


def encode_mix_batch(batch):
    raw = canonical_bytes(batch_record(batch))
    if len(raw) > MAX_BATCH_JSON_BYTES:
        raise SequenceLimitError("Mix batch exceeds JSON budget")
    return raw


def mix_batch_sha256(batch):
    return sha256(encode_mix_batch(batch)).hexdigest()


def _quality(value):
    return MixQualityGate(**_object(value, (), ("max_peak", "min_rms", "max_rms")))


def parse_mix_batch(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_BATCH_JSON_BYTES:
        raise SequenceLimitError("Expected bounded nonempty mix batch JSON")
    _check_nesting(raw)
    try:
        root = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                          parse_constant=_bad_constant, parse_int=_parse_int,
                          parse_float=_parse_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SequenceError("Malformed mix batch JSON") from exc
    _object(root, ("schema", "base", "variants"),
            ("baseline_quality", "expected_baseline_wav_sha256"))
    if root["schema"] != SCHEMA:
        raise SequenceError("Unsupported mix batch schema")
    base = parse_mix_plan(canonical_bytes(root["base"]))
    variants = []
    for variant in _array(root["variants"], 1, MAX_VARIANTS):
        fields = _object(variant, ("id", "edit"),
                         ("quality", "expected_mix_sha256", "expected_wav_sha256"))
        variants.append(MixVariant(
            fields["id"], parse_mix_edit(canonical_bytes(fields["edit"])),
            _quality(fields.get("quality", {})), fields.get("expected_mix_sha256"),
            fields.get("expected_wav_sha256"),
        ))
    return MixBatch(base, tuple(variants), _quality(root.get("baseline_quality", {})),
                    root.get("expected_baseline_wav_sha256"))


@dataclass(frozen=True, slots=True)
class CompiledVariant:
    id: str
    plan: MixPlan
    quality: MixQualityGate
    expected_wav_sha256: str | None
    edit_sha256: str | None

    def record(self):
        compiled = compile_mix(self.plan)
        return {
            "id": self.id, "mix_sha256": mix_plan_sha256(self.plan),
            "edit_sha256": self.edit_sha256, "quality": self.quality.record(),
            "format": self.plan.format.record(),
            "expected_wav_sha256": self.expected_wav_sha256,
            "compiled": compiled.record(),
        }


@dataclass(frozen=True, slots=True)
class CompiledBatch:
    variants: tuple[CompiledVariant, ...]
    estimated_wav_bytes: int
    sample_work: int
    automation_work: int
    iterative_work: int
    comparison_work: int

    def record(self):
        return {
            "variants": [item.record() for item in self.variants],
            "estimated_wav_bytes": self.estimated_wav_bytes,
            "sample_work": self.sample_work,
            "automation_work": self.automation_work,
            "iterative_work": self.iterative_work,
            "comparison_work": self.comparison_work,
        }


def _wav_size(plan):
    data = plan.frames * plan.channels * (plan.format.bits // 8)
    return 44 + data + (data & 1)


def compile_mix_batch(batch: MixBatch) -> CompiledBatch:
    if type(batch) is not MixBatch:
        raise SequenceError("Expected mix batch")
    variants = [CompiledVariant(BASELINE, batch.base, batch.baseline_quality,
                                batch.expected_baseline_wav_sha256, None)]
    for item in sorted(batch.variants, key=lambda variant: variant.id):
        result = apply_mix_edit(batch.base, item.edit,
                                expected_result_sha256=item.expected_mix_sha256)
        variants.append(CompiledVariant(item.id, result.plan, item.quality,
                                        item.expected_wav_sha256, result.edit_sha256))
    wav_bytes = sample_work = automation_work = iterative_work = 0
    for item in variants:
        size = _wav_size(item.plan)
        if size > MAX_OUTPUT_WAV_BYTES:
            raise SequenceLimitError("Variant WAV exceeds output byte budget")
        wav_bytes += size
        compiled = compile_mix(item.plan)
        sample_work += compiled.estimated_sample_work
        automation_work += compiled.automation_work
        iterative_work += compiled.iterative_work
    comparison_work = batch.base.frames * batch.base.channels * (len(variants) - 1)
    if wav_bytes > MAX_BATCH_WAV_BYTES:
        raise SequenceLimitError("Batch exceeds aggregate WAV byte budget")
    if (sample_work > MAX_BATCH_SAMPLE_WORK or automation_work > MAX_BATCH_AUTOMATION_WORK
            or iterative_work > MAX_BATCH_ITERATIVE_WORK
            or comparison_work > MAX_BATCH_COMPARISON_WORK):
        raise SequenceLimitError("Batch exceeds aggregate processing work budget")
    return CompiledBatch(tuple(variants), wav_bytes, sample_work, automation_work,
                         iterative_work, comparison_work)


def _validate_archive(batch, archive):
    if type(archive) is not VerifiedStemArchive:
        raise SequenceError("Expected verified stem archive")
    return LoadedMixProject(batch.base, archive, mix_plan_sha256(batch.base))


def _receipt(body):
    return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def inspect_mix_batch(batch: MixBatch, archive: VerifiedStemArchive):
    compiled = compile_mix_batch(batch)
    loaded = _validate_archive(batch, archive)
    return _receipt({
        "schema": "sonumio-sample-bank-batch-inspection-v1",
        "batch_sha256": mix_batch_sha256(batch),
        "archive_sha256": archive.archive_sha256,
        "input_digests": {key: digest_audio(audio) for key, audio in loaded.inputs.items()},
        "compiled": compiled.record(),
        "original_source_replay_verified": archive.replay_verified,
        "audio_rendered": False,
    })


def _decoded_delta(reference, candidate):
    if reference.spec != candidate.spec:
        raise SequenceError("Variant output geometry differs from baseline")
    a = reference.samples.astype(np.float64)
    b = candidate.samples.astype(np.float64)
    delta = b - a
    return {
        "difference_peak": float(np.max(np.abs(delta))),
        "difference_rms": _rms(delta),
        "coherence": _correlation(a, b),
        "changed_samples": int(np.count_nonzero(delta)),
        "candidate_pcm_sha256": digest_audio(candidate),
        "reference_pcm_sha256": digest_audio(reference),
    }


@dataclass(frozen=True, slots=True)
class VariantRender:
    id: str
    wav: bytes
    receipt: dict
    baseline_comparison: dict | None


@dataclass(frozen=True, slots=True)
class BatchRender:
    outputs: tuple[VariantRender, ...]
    receipt: dict


def render_mix_batch(batch: MixBatch, archive: VerifiedStemArchive) -> BatchRender:
    compiled = compile_mix_batch(batch)
    _validate_archive(batch, archive)
    outputs = []
    baseline = None
    total = 0
    for item in compiled.variants:
        loaded = LoadedMixProject(item.plan, archive, mix_plan_sha256(item.plan))
        result = _render_mix_project(
            loaded, expected_wav_sha256=item.expected_wav_sha256,
            check_render=lambda stats: item.quality.check_render(item.id, stats),
        )
        total += len(result.wav)
        if total > MAX_BATCH_WAV_BYTES:
            raise SequenceLimitError("Rendered batch exceeds aggregate WAV byte budget")
        decoded = decode_wav_bytes(result.wav)
        if item.id == BASELINE:
            baseline = decoded
            comparison = None
        else:
            comparison = _decoded_delta(baseline, decoded)
        outputs.append(VariantRender(item.id, result.wav, result.receipt, comparison))
    receipt = _receipt({
        "schema": "sonumio-sample-bank-mix-batch-render-v1",
        "batch_sha256": mix_batch_sha256(batch),
        "archive_sha256": archive.archive_sha256,
        "compiled": compiled.record(),
        "outputs": [{
            "id": item.id, "wav_sha256": item.receipt["wav_sha256"],
            "wav_bytes": len(item.wav), "receipt": item.receipt,
            "baseline_comparison": item.baseline_comparison,
        } for item in outputs],
        "aggregate_wav_bytes": total,
        "original_source_replay_verified": archive.replay_verified,
        "all_quality_gates_passed": True,
    })
    return BatchRender(tuple(outputs), receipt)
