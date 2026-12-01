"""Deterministic note-to-voice compiler for a source-bound sample bank."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import math
from types import MappingProxyType
from typing import Mapping

from .errors import AudioLimitError
from .sample_instrument_model import (
    CONTROL_DEFAULTS, MAX_POLYPHONY, MAX_VOICES, InstrumentBank, InstrumentNote,
    InstrumentPart, InstrumentProgram, InstrumentRenderOptions, InstrumentScore,
    InstrumentZone, PerformanceLane,
)
from .sample_instrument_expression import CompiledNoteCurves, FrameCurve, compile_note_curves
from .sample_instrument_tuning import key_offset
from .sample_instrument_sinc import MAX_SINC_WORK, SINC_MODES, sinc_geometry
from .sample_sequence import MAX_FRAMES, SequenceError, _integer
from .sample_sequence_project import SourceIdentity

MAX_VOICE_FRAMES = 24_000_000
MAX_VOICE_SEGMENTS = 65_536
MAX_NOTE_ZONE_CHECKS = 1_048_576
MIN_PLAYBACK_RATIO = 1 / 64
MAX_PLAYBACK_RATIO = 64.


@dataclass(frozen=True, slots=True)
class FrameControl:
    """Right-continuous step control on the output sample clock.

    When multiple ticks round to the same frame, the last authored point
    wins. Control changes at a note-off frame apply before note-off.
    """
    frames: tuple[int, ...]
    values: tuple[float, ...]

    def value_at(self, frame: int) -> float:
        return self.values[bisect_right(self.frames, frame) - 1]

    def boundaries(self, start: int, stop: int) -> tuple[int, ...]:
        return self.frames[bisect_right(self.frames, start):bisect_right(self.frames, stop - 1)]


def compile_control(lane: PerformanceLane | None, control: str, clock) -> FrameControl:
    points = {0: CONTROL_DEFAULTS[control]}
    if lane is not None:
        for point in lane.points:
            points[clock.frame(point.tick)] = float(point.value)
    # Remove redundant steps after collision resolution.
    frames, values = [], []
    for frame, value in sorted(points.items()):
        if not values or value != values[-1]:
            frames.append(frame)
            values.append(value)
    return FrameControl(tuple(frames), tuple(values))


@dataclass(frozen=True, slots=True)
class PitchSegment:
    """Absolute output interval and continuous source-distance origin."""
    start: int
    stop: int
    origin: float
    ratio: float
    log_step: float = 0.

    def distance(self, frame: int) -> float:
        n = frame - self.start
        if self.log_step == 0.:
            return self.origin + n * self.ratio
        # A linear cents ramp gives a geometric series of source advances.
        # Sum analytically from the fixed segment origin, not block state.
        return self.origin + self.ratio * (math.expm1(self.log_step * n) / math.expm1(self.log_step))

    def ratio_at(self, frame: int) -> float:
        return self.ratio if self.log_step == 0. else self.ratio * math.exp(self.log_step * (frame - self.start))

    @property
    def maximum_ratio(self) -> float:
        return max(self.ratio, self.ratio_at(self.stop - 1))

    @property
    def minimum_ratio(self) -> float:
        return min(self.ratio, self.ratio_at(self.stop - 1))


@dataclass(frozen=True, slots=True)
class CompiledVoice:
    note: str
    part: str
    program: str
    zone: InstrumentZone
    source: str
    key: int
    velocity: int
    start: int
    note_off: int
    release_start: int
    stop: int
    gain: float
    pan: float
    pitch: tuple[PitchSegment, ...]
    curves: CompiledNoteCurves = CompiledNoteCurves()
    choke_start: int | None = None
    loop_exit_distance: int | None = None

    @property
    def frames(self) -> int:
        return self.stop - self.start

    def summary(self) -> dict:
        return {"note": self.note, "part": self.part, "program": self.program,
                "zone": self.zone.name, "source": self.source, "key": self.key,
                "velocity": self.velocity, "start": self.start,
                "note_off": self.note_off, "release_start": self.release_start,
                "stop": self.stop, "gain": self.gain, "pan": self.pan,
                "pitch_segments": [asdict(segment) for segment in self.pitch],
                "note_curves": asdict(self.curves), "trigger": self.zone.trigger,
                "choke_start": self.choke_start, "loop_exit_distance": self.loop_exit_distance}


@dataclass(frozen=True, slots=True)
class PartControls:
    bend: FrameControl
    expression: FrameControl
    pan: FrameControl
    sustain: FrameControl


@dataclass(frozen=True, slots=True)
class CompiledInstrumentScore:
    body_frames: int
    frames: int
    sample_rate: int
    channels: int
    voices: tuple[CompiledVoice, ...]
    controls: Mapping[str, PartControls]
    skipped_muted: int
    skipped_probability: int
    unmapped_notes: tuple[str, ...]
    peak_polyphony: int
    voice_frames: int
    pitch_segments: int
    sinc_tap_products: int

    def summary(self, *, include_voices: bool = False) -> dict:
        result = {"protocol": "sonumio-compiled-instrument-score-v1",
                  "sample_rate": self.sample_rate, "channels": self.channels,
                  "body_frames": self.body_frames, "frames": self.frames,
                  "voice_count": len(self.voices), "voice_frames": self.voice_frames,
                  "pitch_segments": self.pitch_segments, "sinc_tap_products": self.sinc_tap_products,
                  "peak_polyphony": self.peak_polyphony,
                  "skipped_muted": self.skipped_muted, "skipped_probability": self.skipped_probability,
                  "unmapped_notes": list(self.unmapped_notes), "model_inference": False,
                  "anti_aliasing_guaranteed": False, "real_time_guaranteed": False}
        if include_voices:
            result["voices"] = [voice.summary() for voice in self.voices]
        return result


def _selected(note: InstrumentNote, seed: int) -> bool:
    if note.chance_per_mille == 1000:
        return True
    if note.chance_per_mille == 0:
        return False
    # Stable under reordering and unrelated note insertions.
    payload = b"sonumio-instrument-note-chance-v1\0" + seed.to_bytes(8, "little") + note.name.encode("ascii")
    return int.from_bytes(sha256(payload).digest()[:8], "little") * 1000 < note.chance_per_mille * 2**64


def _choose_zones(matched: tuple[InstrumentZone, ...], program: str,
                  part: str, counters: dict[tuple[str, str, str], int]) -> tuple[InstrumentZone, ...]:
    result = [zone for zone in matched if zone.alternate_group is None]
    groups: dict[str, list[InstrumentZone]] = {}
    for zone in matched:
        if zone.alternate_group is not None:
            groups.setdefault(zone.alternate_group, []).append(zone)
    for group, alternatives in sorted(groups.items()):
        key = (part, program, group)
        count = counters.get(key, 0)
        ordered = sorted(alternatives, key=lambda zone: zone.name)
        result.append(ordered[count % len(ordered)])
        counters[key] = count + 1
    return tuple(sorted(result, key=lambda zone: zone.name))


def _release_frame(note_off: int, body_frames: int, sustain: FrameControl) -> int:
    if note_off >= body_frames or not sustain.value_at(note_off):
        return note_off
    index = bisect_right(sustain.frames, note_off)
    for frame, value in zip(sustain.frames[index:], sustain.values[index:]):
        if frame >= body_frames:
            break
        if not value:
            return frame
    # An unclosed pedal cannot make a finite score unbounded.
    return body_frames


def _pitch_ratio(asset: SourceIdentity, zone: InstrumentZone, program: InstrumentProgram,
                 key: int, bend: float, output_rate: int, note_cents: float = 0.) -> float:
    cents = 100 * (key - zone.root_note) + zone.tuning_cents + key_offset(program.key_tuning_cents, key) + bend * program.bend_range_cents + note_cents
    ratio = asset.sample_rate / output_rate * 2. ** (cents / 1200.)
    if not MIN_PLAYBACK_RATIO <= ratio <= MAX_PLAYBACK_RATIO:
        raise SequenceError("source/output pitch ratio exceeds supported playback range")
    return ratio


def _pitch_plan(asset: SourceIdentity, zone: InstrumentZone, program: InstrumentProgram,
                key: int, start: int, stop: int, bend: FrameControl,
                output_rate: int, note_pitch: FrameCurve | None = None) -> tuple[PitchSegment, ...]:
    boundaries = (start, *sorted(set(bend.boundaries(start, stop)) | set(note_pitch.boundaries(start, stop) if note_pitch else ())), stop)
    distance = 0.
    result = []
    for left, right in zip(boundaries, boundaries[1:]):
        ratio = _pitch_ratio(asset, zone, program, key, bend.value_at(left), output_rate,
                             note_pitch.value_at(left) if note_pitch else 0.)
        log_step = math.log(2.) / 1200. * note_pitch.slope_at(left) if note_pitch else 0.
        segment = PitchSegment(left, right, distance, ratio, log_step)
        if not MIN_PLAYBACK_RATIO <= segment.minimum_ratio <= segment.maximum_ratio <= MAX_PLAYBACK_RATIO:
            raise SequenceError("note pitch ramp exceeds supported playback range")
        if zone.interpolation in SINC_MODES:
            sinc_geometry(zone.interpolation, segment.maximum_ratio)
        if zone.loop is None:
            span = zone.stop - zone.start
            if distance >= span:
                break
            if segment.distance(right - 1) >= span:
                # Find first frame at or beyond the end, using the exact
                # same float64 arithmetic that random-access rendering uses.
                lo, hi = left, right
                while lo < hi:
                    middle = (lo + hi) // 2
                    if segment.distance(middle) >= span:
                        hi = middle
                    else:
                        lo = middle + 1
                if lo > left:
                    result.append(PitchSegment(left, lo, distance, ratio, log_step))
                break
        result.append(segment)
        distance = segment.distance(right)
    return tuple(result)


def _release_exit(zone: InstrumentZone, pitch: tuple[PitchSegment, ...], release: int):
    """Exit at the first forward-loop boundary reached at/after key release.

    Distances remain on the original pitch clock; the integer path changes
    only at the chosen loop boundary. The post-loop tail is a finite source.
    """
    loop = zone.loop
    if loop is None or loop.release_mode != "exit":
        return pitch, None
    high = loop.stop - zone.start
    width = loop.stop - loop.start
    segment = next((s for s in pitch if s.start <= release <= s.stop), None)
    if segment is None:
        return pitch, None
    distance = segment.distance(release)
    exit_distance = high + max(0, math.ceil((distance - high) / width)) * width
    limit = exit_distance + zone.stop - loop.stop
    result = []
    for s in pitch:
        if s.origin >= limit:
            break
        if s.distance(s.stop - 1) < limit:
            result.append(s)
            continue
        lo, hi = s.start, s.stop
        while lo < hi:
            mid = (lo + hi) // 2
            if s.distance(mid) >= limit:
                hi = mid
            else:
                lo = mid + 1
        if lo > s.start:
            result.append(replace(s, stop=lo))
        break
    return tuple(result), exit_distance


def _apply_chokes(voices: list[CompiledVoice]) -> list[CompiledVoice]:
    """Choke previous voices when a later voice starts in their part/group.

    Simultaneous voices layer rather than choking one another. The old
    voice's fade length controls its own tail. Keep original pitch segment
    geometry (including sinc cutoff) even when a voice is truncated.
    """
    groups: dict[tuple[str, str], set[int]] = {}
    for voice in voices:
        if voice.zone.choke_group is not None:
            groups.setdefault((voice.part, voice.zone.choke_group), set()).add(voice.start)
    next_onset = {}
    for group, frames in groups.items():
        ordered = sorted(frames)
        next_onset[group] = dict(zip(ordered, ordered[1:]))
    result = []
    for voice in voices:
        table = next_onset.get((voice.part, voice.zone.choke_group), {})
        onset = table.get(voice.start)
        if onset is not None and onset < voice.stop:
            voice = replace(voice, stop=min(voice.stop, onset + voice.zone.choke_fade), choke_start=onset)
        result.append(voice)
    return result


def _polyphony(voices: list[CompiledVoice]) -> int:
    active = peak = 0
    edges = [(voice.start, 1) for voice in voices] + [(voice.stop, -1) for voice in voices]
    for _, change in sorted(edges):
        active += change
        peak = max(peak, active)
        if peak > MAX_POLYPHONY:
            raise AudioLimitError("instrument exceeds simultaneous voice limit")
    return peak


def compile_instrument(bank: InstrumentBank, score: InstrumentScore,
                       options: InstrumentRenderOptions = InstrumentRenderOptions()) -> CompiledInstrumentScore:
    """Preflight note selection, pitch geometry, source topology and work.

    No PCM is allocated. Probability skips and muted notes do not consume
    round-robin counters. Invalid authored source mappings are still rejected
    even on skipped notes (unless allow_unmapped was explicitly selected).
    """
    if type(bank) is not InstrumentBank or type(score) is not InstrumentScore or type(options) is not InstrumentRenderOptions:
        raise SequenceError("expected instrument bank, score and options")
    programs = {program.name: program for program in bank.programs}
    assets = {asset.name: asset for asset in bank.assets}
    parts = {part.name: part for part in score.parts}
    if any(part.program not in programs for part in score.parts):
        raise SequenceError("score part references unknown instrument program")
    if sum(len(programs[parts[note.part].program].zones) for note in score.notes) > MAX_NOTE_ZONE_CHECKS:
        raise AudioLimitError("note-to-zone matching exceeds work budget")
    clock = score.tempo.clock(options.sample_rate)
    body = clock.frame(score.length_ticks)
    frames = body + score.tail_frames
    _integer(body, "score body frames", 1, MAX_FRAMES)
    options.spec(frames)
    lanes = {(lane.part, lane.control): lane for lane in score.controls}
    controls = {}
    for part in score.parts:
        values = {kind: compile_control(lanes.get((part.name, kind)), kind, clock) for kind in CONTROL_DEFAULTS}
        controls[part.name] = PartControls(**values)
    if options.channels == 1 and any(part.pan or any(controls[part.name].pan.values) for part in score.parts):
        raise SequenceError("mono output does not accept part pan controls")
    voices: list[CompiledVoice] = []
    counters: dict[tuple[str, str, str], int] = {}
    skipped_muted = skipped_probability = total_frames = segments = sinc_work = 0
    unmapped = []
    events = []
    for note in sorted(score.notes, key=lambda item: (item.start_tick, item.name)):
        part = parts[note.part]
        program = programs[part.program]
        key = note.key + part.transpose
        matched = tuple(zone for zone in program.zones if zone.matches(key, note.velocity))
        attacks = tuple(zone for zone in matched if zone.trigger == "attack")
        releases = tuple(zone for zone in matched if zone.trigger == "release")
        start, off = clock.frame(note.start_tick), clock.frame(note.stop_tick)
        if start >= off:
            raise SequenceError("note duration collapsed on output sample clock")
        # A release-only map is not considered a playable attack mapping.
        if not attacks:
            if not options.allow_unmapped:
                raise SequenceError(f"note has no matching sample zone for attack: {note.name}")
            unmapped.append(note.name)
            continue
        curves = compile_note_curves(note.curves, start, off)
        if options.channels == 1 and (note.pan or (curves.pan is not None and any(curves.pan.values))
                or any(zone.pan or assets[zone.source].channels > 1 for zone in matched)):
            raise SequenceError("mono output requires mono unpanned zones and notes")
        if part.muted:
            skipped_muted += 1
            continue
        if not _selected(note, score.seed):
            skipped_probability += 1
            continue
        control = controls[part.name]
        release = _release_frame(off, body, control.sustain)
        events.append((start, note.name, "attack", note, off, release, part, program, key, curves, attacks))
        if releases:
            events.append((release, note.name, "release", note, off, release, part, program, key, curves, releases))
    # Release alternatives follow actual release chronology, not key-on
    # order. Independent attack/release counters avoid cross-trigger drift.
    for start, _, trigger, note, off, release, part, program, key, curves, matched in sorted(events,key=lambda e:e[:3]):
        control = controls[part.name]
        for zone in _choose_zones(matched, program.name + ":" + trigger, part.name, counters):
            if trigger == "release":
                requested_stop = frames + 1
            else:
                requested_stop = release + zone.envelope.release
            scan_stop = min(requested_stop, frames + 1)
            pitch = _pitch_plan(assets[zone.source], zone, program, key, start, scan_stop,
                                control.bend, options.sample_rate, curves.pitch)
            pitch, exit_distance = _release_exit(zone, pitch, release)
            if not pitch:
                raise SequenceError("voice has no playable frames")
            stop = pitch[-1].stop
            if stop > frames:
                raise SequenceError(f"voice extends beyond score tail: {note.name}/{zone.name}")
            gain = part.gain * program.gain * zone.gain * note.gain * (note.velocity / 127) ** program.velocity_exponent
            voices.append(CompiledVoice(note.name, part.name, program.name, zone, zone.source, key,
                                        note.velocity, start, off, release if trigger == "attack" else stop, stop, gain,
                                        part.pan + note.pan + zone.pan, pitch, curves, loop_exit_distance=exit_distance))
            total_frames += stop - start
            segments += len(pitch)
            if zone.interpolation in SINC_MODES:
                sinc_work += sum((segment.stop - segment.start) * sinc_geometry(zone.interpolation, segment.maximum_ratio).taps
                                 * assets[zone.source].channels for segment in pitch)
                if sinc_work > MAX_SINC_WORK:
                    raise AudioLimitError("instrument sinc work exceeds score budget")
            if len(voices) > MAX_VOICES or total_frames > MAX_VOICE_FRAMES or segments > MAX_VOICE_SEGMENTS:
                raise AudioLimitError("instrument voice materialization exceeds combined budget")
    voices = _apply_chokes(voices)
    total_frames = sum(voice.frames for voice in voices)
    voices.sort(key=lambda voice: (voice.start, voice.note, voice.zone.name))
    peak = _polyphony(voices)
    return CompiledInstrumentScore(body, frames, options.sample_rate, options.channels,
                                   tuple(voices), MappingProxyType(controls), skipped_muted,
                                   skipped_probability, tuple(unmapped), peak, total_frames, segments, sinc_work)
