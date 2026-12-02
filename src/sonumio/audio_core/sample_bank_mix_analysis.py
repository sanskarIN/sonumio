"""Bounded PCM diagnostics for stem balancing and alternate-mix comparison.

These are sample-domain measurements, not perceptual loudness, true peak,
or artistic quality judgments. Silence yields null for undefined ratios.
No normalization, clipping, resampling or implicit alignment is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np

from .contracts import AudioBuffer
from .hashing import digest_audio
from .sample_bank import MAX_BANK_SOURCES
from .sample_bank_mixer import MixPlan, render_mix, verify_mix_inputs
from .sample_bank_mixer_wav import LoadedMixProject
from .sample_bank_sequence import SequenceError, SequenceLimitError, integer, number
from .sample_bank_sequence_io import canonical_bytes

MAX_WINDOWS = 2048
MAX_ANALYSIS_WORK = 30_000_000
MAX_PAIR_WORK = 20_000_000


def _audio(value):
    if not isinstance(value, AudioBuffer):
        raise SequenceError("Expected immutable audio buffer")
    return value


def _same_clock(left, right):
    if _audio(left).spec != _audio(right).spec:
        raise SequenceError("Audio comparison requires the same sample clock and layout")


def _db(value):
    return None if value == 0 else 20 * math.log10(value)


def _rms(samples):
    return math.sqrt(float(np.mean(np.square(samples, dtype=np.float64))))


def _correlation(left, right):
    # Uncentered normalized dot product measures coherent addition, not
    # statistical Pearson correlation. Silent signals have no direction.
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = math.sqrt(float(np.dot(a, a))) * math.sqrt(float(np.dot(b, b)))
    if not denominator:
        return None
    return float(np.clip(np.dot(a, b) / denominator, -1, 1))


@dataclass(frozen=True, slots=True)
class AnalysisSettings:
    window_frames: int = 4096
    silence_threshold: float = 1e-5
    peak_limit: float = 1.0
    pairwise: bool = True

    def __post_init__(self):
        integer(self.window_frames, "analysis window frames", 1, 192000)
        object.__setattr__(self, "silence_threshold",
                           number(self.silence_threshold, "silence threshold", 0, 1))
        object.__setattr__(self, "peak_limit", number(self.peak_limit, "peak limit", .001, 1))
        if type(self.pairwise) is not bool:
            raise SequenceError("Invalid pairwise analysis flag")

    def record(self):
        return {
            "window_frames": self.window_frames,
            "silence_threshold": self.silence_threshold,
            "peak_limit": self.peak_limit,
            "pairwise": self.pairwise,
        }


def _regions(frames, settings):
    count = (frames + settings.window_frames - 1) // settings.window_frames
    if count > MAX_WINDOWS:
        raise SequenceLimitError("Audio analysis exceeds window count budget")
    return tuple((start, min(frames, start + settings.window_frames))
                 for start in range(0, frames, settings.window_frames))


def _basic(samples, settings):
    peak = float(np.max(np.abs(samples)))
    rms = _rms(samples)
    return {
        "peak": peak, "peak_dbfs": _db(peak),
        "rms": rms, "rms_dbfs": _db(rms),
        "crest_db": None if rms == 0 else _db(peak / rms),
        "over_limit_samples": int(np.count_nonzero(np.abs(samples) > settings.peak_limit)),
        "over_full_scale_samples": int(np.count_nonzero(np.abs(samples) > 1)),
        "silent_frames": int(np.count_nonzero(np.max(np.abs(samples), axis=0) <=
                                              settings.silence_threshold)),
    }


def _suggested_gain(peak, limit):
    # A suggestion for a final linear gain only. Earlier nonlinear inserts
    # may respond differently, so we never modify the plan automatically.
    return 1.0 if peak <= limit else limit / peak


def _receipt(body):
    return dict(body, receipt_sha256=sha256(canonical_bytes(body)).hexdigest())


def measure_pcm(audio: AudioBuffer, settings: AnalysisSettings = AnalysisSettings()):
    _audio(audio)
    if type(settings) is not AnalysisSettings:
        raise SequenceError("Expected analysis settings")
    regions = _regions(audio.frames, settings)
    if audio.frames * audio.channels > MAX_ANALYSIS_WORK:
        raise SequenceLimitError("PCM analysis exceeds sample work budget")
    samples = audio.samples
    totals = _basic(samples, settings)
    windows = [{
        "start_frame": start, "stop_frame": stop,
        **_basic(samples[:, start:stop], settings),
    } for start, stop in regions]
    channels = [{
        "index": index, **_basic(samples[index:index+1], settings),
        "dc_offset": float(np.mean(samples[index], dtype=np.float64)),
    } for index in range(audio.channels)]
    stereo = None
    if audio.channels == 2:
        left, right = samples.astype(np.float64)
        stereo = {
            "coherence": _correlation(left, right),
            "mid_rms": _rms((left + right) / 2),
            "side_rms": _rms((left - right) / 2),
        }
    return _receipt({
        "schema": "sonumio-pcm-mix-measurement-v1",
        "pcm_sha256": digest_audio(audio),
        "sample_rate": audio.sample_rate, "frames": audio.frames,
        "channels": audio.channels, "settings": settings.record(),
        "totals": totals, "channel_metrics": channels,
        "stereo": stereo, "windows": windows,
        "suggested_final_linear_gain": _suggested_gain(totals["peak"], settings.peak_limit),
        "true_peak_measured": False, "loudness_measured": False,
        "audio_modified": False,
    })


def _delta_metrics(reference, candidate, settings):
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    delta = b - a
    ref_rms = _rms(a)
    delta_rms = _rms(delta)
    return {
        "reference_peak": float(np.max(np.abs(a))),
        "candidate_peak": float(np.max(np.abs(b))),
        "difference_peak": float(np.max(np.abs(delta))),
        "difference_rms": delta_rms,
        "difference_dbfs": _db(delta_rms),
        "relative_difference_db": None if not ref_rms or not delta_rms
                                  else _db(delta_rms / ref_rms),
        "coherence": _correlation(a, b),
        "changed_samples": int(np.count_nonzero(delta)),
        "changed_frames": int(np.count_nonzero(np.max(np.abs(delta), axis=0) >
                                                settings.silence_threshold)),
    }


def compare_pcm(reference: AudioBuffer, candidate: AudioBuffer,
                settings: AnalysisSettings = AnalysisSettings()):
    _same_clock(reference, candidate)
    if type(settings) is not AnalysisSettings:
        raise SequenceError("Expected analysis settings")
    regions = _regions(reference.frames, settings)
    if reference.frames * reference.channels * 2 > MAX_ANALYSIS_WORK:
        raise SequenceLimitError("PCM comparison exceeds sample work budget")
    a, b = reference.samples, candidate.samples
    return _receipt({
        "schema": "sonumio-pcm-mix-comparison-v1",
        "reference_pcm_sha256": digest_audio(reference),
        "candidate_pcm_sha256": digest_audio(candidate),
        "sample_rate": reference.sample_rate, "frames": reference.frames,
        "channels": reference.channels, "settings": settings.record(),
        "totals": _delta_metrics(a, b, settings),
        "windows": [{
            "start_frame": start, "stop_frame": stop,
            **_delta_metrics(a[:, start:stop], b[:, start:stop], settings),
        } for start, stop in regions],
        "alignment_applied": False, "audio_modified": False,
    })


def _pair_metrics(a, b, settings):
    a_peak = np.max(np.abs(a), axis=0)
    b_peak = np.max(np.abs(b), axis=0)
    a_active = a_peak > settings.silence_threshold
    b_active = b_peak > settings.silence_threshold
    return {
        "coherence": _correlation(a, b),
        "both_active_frames": int(np.count_nonzero(a_active & b_active)),
        "either_active_frames": int(np.count_nonzero(a_active | b_active)),
        "sum_peak": float(np.max(np.abs(a.astype(np.float64) + b))),
    }


def analyze_stems(plan: MixPlan, inputs: dict[str, AudioBuffer],
                  settings: AnalysisSettings = AnalysisSettings()):
    if type(settings) is not AnalysisSettings:
        raise SequenceError("Expected analysis settings")
    identities = verify_mix_inputs(plan, inputs)
    regions = _regions(plan.frames, settings)
    ids = [key for key, _ in identities]
    if len(ids) > MAX_BANK_SOURCES:
        raise SequenceLimitError("Too many stem analysis inputs")
    samples = plan.frames * plan.channels
    if samples * max(1, len(ids)) > MAX_ANALYSIS_WORK:
        raise SequenceLimitError("Stem analysis exceeds sample work budget")
    pairs = len(ids) * (len(ids) - 1) // 2 if settings.pairwise else 0
    if samples * pairs > MAX_PAIR_WORK:
        raise SequenceLimitError("Pairwise stem analysis exceeds work budget")
    details = []
    activity = np.zeros(plan.frames, dtype=np.int32)
    peak_sum = np.zeros((plan.channels, plan.frames), dtype=np.float64)
    raw_sum = np.zeros_like(peak_sum)
    for key in ids:
        audio = inputs[key]
        metrics = _basic(audio.samples, settings)
        details.append({
            "source_id": key, "pcm_sha256": digest_audio(audio),
            **metrics,
        })
        activity += np.max(np.abs(audio.samples), axis=0) > settings.silence_threshold
        peak_sum += np.abs(audio.samples)
        raw_sum += audio.samples
    overlap = [{
        "start_frame": start, "stop_frame": stop,
        "max_active_stems": int(np.max(activity[start:stop])),
        "overlapping_frames": int(np.count_nonzero(activity[start:stop] >= 2)),
        "unity_sum_peak": float(np.max(np.abs(raw_sum[:, start:stop]))),
        "absolute_sum_bound": float(np.max(peak_sum[:, start:stop])),
    } for start, stop in regions]
    pair_metrics = []
    if settings.pairwise:
        for index, left in enumerate(ids):
            for right in ids[index+1:]:
                pair_metrics.append({
                    "left": left, "right": right,
                    **_pair_metrics(inputs[left].samples, inputs[right].samples, settings),
                })
    return _receipt({
        "schema": "sonumio-sample-bank-stem-analysis-v1",
        "sample_rate": plan.sample_rate, "frames": plan.frames,
        "channels": plan.channels, "settings": settings.record(),
        "stems": details, "pairs": pair_metrics, "windows": overlap,
        "unity_sum_peak": float(np.max(np.abs(raw_sum))),
        "absolute_sum_bound": float(np.max(peak_sum)),
        "peak_simultaneous_stems": int(np.max(activity)),
        "overlapping_frames": int(np.count_nonzero(activity >= 2)),
        "mixer_controls_applied": False, "audio_modified": False,
    })


def analyze_mix_project(loaded: LoadedMixProject,
                        settings: AnalysisSettings = AnalysisSettings()):
    if type(loaded) is not LoadedMixProject:
        raise SequenceError("Expected loaded mix project")
    stems = analyze_stems(loaded.plan, loaded.inputs, settings)
    result = render_mix(loaded.plan, loaded.inputs)
    measurement = measure_pcm(result.audio, settings)
    comparison = compare_pcm(loaded.archive.master.decoded, result.audio, settings)
    return _receipt({
        "schema": "sonumio-sample-bank-remix-analysis-v1",
        "plan_bytes_sha256": loaded.input_sha256,
        "archive_sha256": loaded.archive.archive_sha256,
        "stems": stems, "render": result.receipt(),
        "measurement": measurement, "archived_master_comparison": comparison,
        "original_source_replay_verified": loaded.archive.replay_verified,
        "audio_published": False,
    })
