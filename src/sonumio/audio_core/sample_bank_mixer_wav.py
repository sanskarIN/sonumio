"""Verified offline remix of a rendered sample-bank stem archive.

The archive digest and each decoded stem digest are pinned. The archive
can be structurally verified without the original sample library; this
module never promotes structural verification to original-source replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from ..atomic_cli_wav import publish_generated_wav
from .hashing import digest_audio, digest_file
from .sample_bank_mixer import (
    MASTER_BUS, MixBus, MixPlan, MixSend, MixTrack,
    compile_mix, render_mix, verify_mix_inputs,
)
from .sample_bank_mixer_io import (
    encode_mix_plan, mix_plan_sha256, parse_mix_plan,
)
from .sample_bank_project import ExportFormat, MAX_OUTPUT_WAV_BYTES, _distinct, _expect
from .sample_bank_stem_archive import VerifiedStemArchive, read_stem_archive_file
from .sample_bank_stems import encode_stem
from .sample_bank_sequence import SequenceError, SequenceLimitError
from .sample_bank_sequence_cli import read_plan_bytes
from .sample_bank_sequence_io import canonical_bytes, validate_digest


def _archive_inputs(archive):
    if type(archive) is not VerifiedStemArchive:
        raise SequenceError("Expected verified stem archive")
    return {stem.source_id: stem.decoded for stem in archive.stems}


def identity_mix_plan(archive: VerifiedStemArchive, *,
                      format: ExportFormat | None = None) -> MixPlan:
    """Create direct unity sends, not a promise of original master equality."""
    inputs = _archive_inputs(archive)
    master = archive.master.decoded
    if format is None:
        format = ExportFormat(archive.master.record["bits"])
    return MixPlan(
        master.sample_rate, master.frames, master.channels,
        tuple(MixTrack(key, digest_audio(audio), (MixSend(MASTER_BUS),))
              for key, audio in sorted(inputs.items())),
        (MixBus(MASTER_BUS),), format, archive.archive_sha256,
    )


def template_mix_plan(archive_path, *, expected_archive_sha256=None,
                      format=None) -> bytes:
    archive = read_stem_archive_file(
        archive_path, expected_sha256=expected_archive_sha256,
    )
    return encode_mix_plan(identity_mix_plan(archive, format=format))


@dataclass(frozen=True, slots=True)
class LoadedMixProject:
    plan: MixPlan
    archive: VerifiedStemArchive
    input_sha256: str

    def __post_init__(self):
        if type(self.plan) is not MixPlan:
            raise SequenceError("Expected mix plan")
        validate_digest(self.input_sha256)
        inputs = _archive_inputs(self.archive)
        if self.plan.archive_sha256 is None:
            raise SequenceError("File-based mix requires an archive SHA-256 pin")
        _expect(self.archive.archive_sha256, self.plan.archive_sha256, "Stem archive")
        if self.archive.master.decoded.spec != self.plan.spec:
            raise SequenceError("Mix geometry differs from archived master")
        verify_mix_inputs(self.plan, inputs)

    @property
    def inputs(self):
        return _archive_inputs(self.archive)


def load_mix_project(plan_path, archive_path, *,
                     expected_plan_bytes_sha256=None,
                     expected_plan_sha256=None,
                     expected_archive_sha256=None):
    raw, raw_digest = read_plan_bytes(
        Path(plan_path), expected_sha256=expected_plan_bytes_sha256,
    )
    plan = parse_mix_plan(raw)
    if plan.archive_sha256 is None:
        raise SequenceError("File-based mix requires an archive SHA-256 pin")
    _expect(mix_plan_sha256(plan), expected_plan_sha256, "Canonical mix plan")
    _expect(plan.archive_sha256, expected_archive_sha256, "Stem archive pin")
    archive = read_stem_archive_file(archive_path, expected_sha256=plan.archive_sha256)
    return LoadedMixProject(plan, archive, raw_digest)


def _provenance(loaded):
    return {
        "plan_bytes_sha256": loaded.input_sha256,
        "plan_sha256": mix_plan_sha256(loaded.plan),
        "archive_sha256": loaded.archive.archive_sha256,
        "archive_bytes": loaded.archive.archive_bytes,
        "archive_pcm_verified": True,
        "original_source_replay_verified": loaded.archive.replay_verified,
        "archive_signature_verified": False,
        "format": loaded.plan.format.record(),
    }


def _receipt(body):
    return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def inspect_mix_project(loaded: LoadedMixProject) -> dict:
    if type(loaded) is not LoadedMixProject:
        raise SequenceError("Expected loaded mix project")
    plan = loaded.plan
    return _receipt({
        "schema": "sonumio-sample-bank-mix-inspection-v1",
        **_provenance(loaded),
        "sample_rate": plan.sample_rate,
        "frames": plan.frames,
        "channels": plan.channels,
        "input_digests": dict(verify_mix_inputs(plan, loaded.inputs)),
        "compiled": compile_mix(plan).record(),
        "audio_rendered": False,
    })


@dataclass(frozen=True, slots=True)
class MixProjectRender:
    wav: bytes
    receipt: dict


def render_mix_project(loaded: LoadedMixProject, *,
                       expected_output_pcm_sha256=None,
                       expected_wav_sha256=None) -> MixProjectRender:
    return _render_mix_project(
        loaded, expected_output_pcm_sha256=expected_output_pcm_sha256,
        expected_wav_sha256=expected_wav_sha256,
    )


def _render_mix_project(loaded: LoadedMixProject, *,
                        expected_output_pcm_sha256=None,
                        expected_wav_sha256=None,
                        check_render=None) -> MixProjectRender:
    """Check optional sample-domain constraints before allocating encoded WAV."""
    if type(loaded) is not LoadedMixProject:
        raise SequenceError("Expected loaded mix project")
    if expected_wav_sha256 is not None:
        validate_digest(expected_wav_sha256)
    result = render_mix(
        loaded.plan, loaded.inputs,
        expected_output_pcm_sha256=expected_output_pcm_sha256,
    )
    render_receipt = result.receipt()
    if check_render is not None:
        check_render(render_receipt)
    encoded = encode_stem(result.audio, loaded.plan.format.settings())
    if len(encoded.wav) > MAX_OUTPUT_WAV_BYTES:
        raise SequenceLimitError("Remix WAV exceeds output byte budget")
    digest = encoded.record["wav_sha256"]
    _expect(digest, expected_wav_sha256, "Remix WAV")
    return MixProjectRender(encoded.wav, _receipt({
        "schema": "sonumio-sample-bank-mix-export-v1",
        **_provenance(loaded),
        "render": render_receipt,
        "encoding": encoded.record,
        "wav_sha256": digest,
        "wav_bytes": len(encoded.wav),
        "decoded_output_pcm_sha256": encoded.record["decoded_pcm_sha256"],
        "audio_rendered": True,
    }))


def export_mix_project(plan_path, archive_path, destination, *,
                       expected_plan_bytes_sha256=None,
                       expected_plan_sha256=None, expected_archive_sha256=None,
                       expected_output_pcm_sha256=None, expected_wav_sha256=None,
                       overwrite=False, create_parent=False):
    if type(overwrite) is not bool or type(create_parent) is not bool:
        raise SequenceError("Invalid mix export flags")
    target = Path(destination)
    if target.suffix.lower() != ".wav":
        raise SequenceError("Remix output must end in .wav")
    sources = (Path(plan_path), Path(archive_path))
    _distinct(target, sources)
    loaded = load_mix_project(
        plan_path, archive_path,
        expected_plan_bytes_sha256=expected_plan_bytes_sha256,
        expected_plan_sha256=expected_plan_sha256,
        expected_archive_sha256=expected_archive_sha256,
    )
    result = render_mix_project(
        loaded, expected_output_pcm_sha256=expected_output_pcm_sha256,
        expected_wav_sha256=expected_wav_sha256,
    )
    _distinct(target, sources)
    published = publish_generated_wav(
        target, result.wav, overwrite=overwrite, create_parent=create_parent,
        expected_sha256=result.receipt["wav_sha256"],
    )
    if published.wav_sha256 != result.receipt["wav_sha256"]:
        raise RuntimeError("Published remix digest differs from render receipt")
    return result.receipt


def verify_mix_project_wav(plan_path, archive_path, output, *,
                           expected_plan_bytes_sha256=None,
                           expected_plan_sha256=None, expected_archive_sha256=None,
                           expected_output_pcm_sha256=None, expected_wav_sha256=None):
    loaded = load_mix_project(
        plan_path, archive_path,
        expected_plan_bytes_sha256=expected_plan_bytes_sha256,
        expected_plan_sha256=expected_plan_sha256,
        expected_archive_sha256=expected_archive_sha256,
    )
    result = render_mix_project(
        loaded, expected_output_pcm_sha256=expected_output_pcm_sha256,
        expected_wav_sha256=expected_wav_sha256,
    )
    _expect(digest_file(output, max_bytes=MAX_OUTPUT_WAV_BYTES),
            result.receipt["wav_sha256"], "Existing remix WAV")
    return result.receipt
