"""Author multisample instruments from explicit, immutable source captures.

Root-note and velocity anchors are partitioned by nearest anchor with ties
assigned to the lower anchor. Multiple captures at one root/velocity anchor
become round-robin variants. Coverage analysis includes alternative groups
as one sounding layer and separately reports all matching sample zones.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .contracts import AudioBuffer
from .errors import AudioLimitError
from .sample_instrument_model import (
    MAX_INSTRUMENT_ASSET_BYTES, MAX_INSTRUMENT_ASSETS, MAX_INSTRUMENT_ZONES,
    InstrumentBank, InstrumentProgram, InstrumentZone, SampleLoop, VoiceEnvelope,
)
from .sample_sequence import MAX_FRAMES, SequenceError, _integer, _label, _number, _tuple
from .sample_sequence_project import SourceIdentity


@dataclass(frozen=True, slots=True)
class SampleCapture:
    """One manually identified root and velocity recording.

    Root and velocity are metadata supplied by the author, not inferred from
    a filename or a neural audio model. No tuning or level correction is
    performed. The optional loop must be inside the source region.
    """
    name: str
    source: str
    root_note: int
    velocity: int
    start: int
    stop: int
    tuning_cents: float = 0.
    gain: float = 1.
    pan: float = 0.
    envelope: VoiceEnvelope = VoiceEnvelope()
    loop: SampleLoop | None = None
    reverse: bool = False
    interpolation: str = "linear"
    trigger: str = "attack"
    choke_group: str | None = None
    choke_fade: int = 0

    def __post_init__(self) -> None:
        _integer(self.root_note, "capture root note", 0, 127)
        _integer(self.velocity, "capture velocity anchor", 1, 127)
        # Reuse all of the actual zone contracts instead of maintaining a
        # subtly different set of validation rules in the authoring layer.
        self.as_zone(0, 127, 1, 127, None)

    def as_zone(self, key_low: int, key_high: int, velocity_low: int,
                velocity_high: int, alternate_group: str | None) -> InstrumentZone:
        return InstrumentZone(self.name, self.source, self.start, self.stop, self.root_note,
                              key_low, key_high, velocity_low, velocity_high,
                              self.tuning_cents, self.gain, self.pan, self.envelope,
                              self.loop, alternate_group, self.reverse, self.interpolation, self.trigger, self.choke_group, self.choke_fade)


@dataclass(frozen=True, slots=True)
class MultisamplePlan:
    name: str
    captures: tuple[SampleCapture, ...]
    key_low: int = 0
    key_high: int = 127
    velocity_low: int = 1
    velocity_high: int = 127
    gain: float = 1.
    velocity_exponent: float = 1.
    bend_range_cents: float = 200.

    def __post_init__(self) -> None:
        _label(self.name, "multisample program name")
        _tuple(self.captures, SampleCapture, "multisample captures", 1, MAX_INSTRUMENT_ZONES)
        _integer(self.key_low, "mapping low key", 0, 127)
        _integer(self.key_high, "mapping high key", self.key_low, 127)
        _integer(self.velocity_low, "mapping low velocity", 1, 127)
        _integer(self.velocity_high, "mapping high velocity", self.velocity_low, 127)
        _number(self.gain, "program gain", 0, 2)
        _number(self.velocity_exponent, "velocity exponent", 0, 4)
        _number(self.bend_range_cents, "bend range", 0, 2400)
        if len({capture.name for capture in self.captures}) != len(self.captures):
            raise SequenceError("duplicate capture name")
        if any(not self.key_low <= capture.root_note <= self.key_high
               or not self.velocity_low <= capture.velocity <= self.velocity_high for capture in self.captures):
            raise SequenceError("capture anchor lies outside declared mapping range")


def partition_anchors(anchors: tuple[int, ...], low: int, high: int) -> tuple[tuple[int, int, int], ...]:
    """Return (anchor, inclusive low, inclusive high) with no overlaps/gaps."""
    _integer(low, "partition low", 0, 127)
    _integer(high, "partition high", low, 127)
    if (type(anchors) is not tuple or not anchors or len(anchors) > 128
            or any(type(anchor) is not int or not low <= anchor <= high for anchor in anchors)
            or anchors != tuple(sorted(set(anchors)))):
        raise SequenceError("anchors must be unique increasing integers in range")
    result = []
    start = low
    for index, anchor in enumerate(anchors):
        stop = (anchor + anchors[index + 1]) // 2 if index + 1 < len(anchors) else high
        result.append((anchor, start, stop))
        start = stop + 1
    return tuple(result)


def author_multisample(plan: MultisamplePlan) -> InstrumentProgram:
    if type(plan) is not MultisamplePlan:
        raise SequenceError("expected multisample plan")
    zones = []
    for trigger in ("attack", "release"):
        roots: dict[int, dict[int, list[SampleCapture]]] = {}
        for capture in plan.captures:
            if capture.trigger == trigger:
                roots.setdefault(capture.root_note, {}).setdefault(capture.velocity, []).append(capture)
        if not roots:
            continue
        for root, lo, hi in partition_anchors(tuple(sorted(roots)), plan.key_low, plan.key_high):
            velocities = roots[root]
            for velocity, vlo, vhi in partition_anchors(tuple(sorted(velocities)), plan.velocity_low, plan.velocity_high):
                captures = sorted(velocities[velocity], key=lambda capture: capture.name)
                group = (f"rr-{root}-{velocity}" if trigger == "attack" else f"release-{root}-{velocity}") if len(captures) > 1 else None
                zones.extend(capture.as_zone(lo, hi, vlo, vhi, group) for capture in captures)
    return InstrumentProgram(plan.name, tuple(zones), plan.gain, plan.velocity_exponent, plan.bend_range_cents)


@dataclass(frozen=True, slots=True)
class AuthoredBank:
    bank: InstrumentBank
    sources: Mapping[str, AudioBuffer]


def bind_authored_programs(programs: tuple[InstrumentProgram, ...],
                           sources: Mapping[str, AudioBuffer]) -> AuthoredBank:
    if (type(programs) is not tuple or not programs
            or any(type(program) is not InstrumentProgram for program in programs)):
        raise SequenceError("expected authored instrument programs")
    if not isinstance(sources, Mapping):
        raise SequenceError("expected explicit source mapping")
    names = {zone.source for program in programs for zone in program.zones}
    if len(names) > MAX_INSTRUMENT_ASSETS or set(sources) != names:
        raise SequenceError("authored source names must exactly match program zones")
    snapshot = dict(sources)
    if any(not isinstance(audio, AudioBuffer) for audio in snapshot.values()):
        raise SequenceError("expected immutable AudioBuffer assets")
    if sum(audio.spec.byte_count for audio in snapshot.values()) > MAX_INSTRUMENT_ASSET_BYTES:
        raise AudioLimitError("authored sample bank exceeds aggregate source budget")
    assets = tuple(SourceIdentity.from_audio(name, snapshot[name]) for name in sorted(names))
    bank = InstrumentBank(assets, programs)
    return AuthoredBank(bank, MappingProxyType(snapshot))


@dataclass(frozen=True, slots=True)
class CoverageSpan:
    key: int
    velocity_low: int
    velocity_high: int
    matching_zones: int
    sounding_layers: int


@dataclass(frozen=True, slots=True)
class ProgramCoverage:
    program: str
    total_cells: int
    covered_cells: int
    gap_cells: int
    layered_cells: int
    alternate_cells: int
    max_matching_zones: int
    max_sounding_layers: int
    spans: tuple[CoverageSpan, ...]

    def as_dict(self, *, include_spans: bool = False) -> dict:
        result = {"program": self.program, "total_cells": self.total_cells,
                  "covered_cells": self.covered_cells, "gap_cells": self.gap_cells,
                  "layered_cells": self.layered_cells, "alternate_cells": self.alternate_cells,
                  "max_matching_zones": self.max_matching_zones,
                  "max_sounding_layers": self.max_sounding_layers}
        if include_spans:
            result["spans"] = [asdict(span) for span in self.spans]
        return result


def coverage_matrices(program: InstrumentProgram, *, trigger: str = "attack") -> tuple[np.ndarray, np.ndarray]:
    """Exact 128 by 127 zone and sounding-layer counts via rectangle sums."""
    if type(program) is not InstrumentProgram:
        raise SequenceError("expected instrument program")
    if trigger not in ("attack", "release"):
        raise SequenceError("invalid coverage trigger")
    total = np.zeros((129, 128), dtype=np.int32)
    single = np.zeros_like(total)
    groups: dict[str, np.ndarray] = {}

    def add(grid: np.ndarray, zone: InstrumentZone) -> None:
        a, b = zone.key_low, zone.key_high + 1
        c, d = zone.velocity_low - 1, zone.velocity_high
        grid[a, c] += 1
        grid[b, c] -= 1
        grid[a, d] -= 1
        grid[b, d] += 1

    for zone in program.zones:
        if zone.trigger != trigger:
            continue
        add(total, zone)
        if zone.alternate_group is None:
            add(single, zone)
        else:
            if zone.alternate_group not in groups:
                groups[zone.alternate_group] = np.zeros_like(total)
            add(groups[zone.alternate_group], zone)

    def expand(grid: np.ndarray) -> np.ndarray:
        return grid.cumsum(axis=0).cumsum(axis=1)[:-1, :-1].astype(np.int32)

    matches = expand(total)
    layers = expand(single)
    for grid in groups.values():
        layers += expand(grid) > 0
    return matches, layers


def inspect_program_coverage(program: InstrumentProgram, *, key_low: int = 0, key_high: int = 127,
                             velocity_low: int = 1, velocity_high: int = 127,
                             include_spans: bool = False, trigger: str = "attack") -> ProgramCoverage:
    _integer(key_low, "coverage low key", 0, 127)
    _integer(key_high, "coverage high key", key_low, 127)
    _integer(velocity_low, "coverage low velocity", 1, 127)
    _integer(velocity_high, "coverage high velocity", velocity_low, 127)
    if type(include_spans) is not bool:
        raise SequenceError("include_spans must be boolean")
    matches, layers = coverage_matrices(program, trigger=trigger)
    matches = matches[key_low:key_high + 1, velocity_low - 1:velocity_high]
    layers = layers[key_low:key_high + 1, velocity_low - 1:velocity_high]
    spans = []
    if include_spans:
        for index, (match_row, layer_row) in enumerate(zip(matches, layers)):
            start = 0
            for stop in range(1, len(match_row) + 1):
                if stop == len(match_row) or match_row[stop] != match_row[start] or layer_row[stop] != layer_row[start]:
                    spans.append(CoverageSpan(index + key_low, start + velocity_low, stop + velocity_low - 1,
                                              int(match_row[start]), int(layer_row[start])))
                    start = stop
    covered = int(np.count_nonzero(matches))
    return ProgramCoverage(program.name, int(matches.size), covered, int(matches.size) - covered,
                           int(np.count_nonzero(layers > 1)), int(np.count_nonzero(matches > layers)),
                           int(matches.max()), int(layers.max()), tuple(spans))


@dataclass(frozen=True, slots=True)
class ZonePitchRange:
    zone: str
    source: str
    lowest_ratio: float
    highest_ratio: float
    source_rate: int
    output_rate: int
    exceeds_compiler_limits: bool
    downsampling_filter_needed: bool
    sinc_selected: bool


def inspect_zone_pitch_ranges(bank: InstrumentBank, program_name: str, output_rate: int) -> tuple[ZonePitchRange, ...]:
    from .contracts import check_rate
    from .sample_instrument_compile import MAX_PLAYBACK_RATIO, MIN_PLAYBACK_RATIO
    from .sample_instrument_sinc import MAX_SINC_RATIO, SINC_MODES
    if type(bank) is not InstrumentBank:
        raise SequenceError("expected instrument bank")
    _label(program_name, "program name")
    check_rate(output_rate)
    programs = {program.name: program for program in bank.programs}
    if program_name not in programs:
        raise SequenceError("unknown instrument program")
    program = programs[program_name]
    sources = {asset.name: asset for asset in bank.assets}
    results = []
    from .sample_instrument_tuning import key_offset
    for zone in program.zones:
        rate = sources[zone.source].sample_rate
        cents = [100 * (key - zone.root_note) + zone.tuning_cents + key_offset(program.key_tuning_cents, key)
                 for key in range(zone.key_low, zone.key_high + 1)]
        low = rate / output_rate * 2 ** ((min(cents) - program.bend_range_cents) / 1200)
        high = rate / output_rate * 2 ** ((max(cents) + program.bend_range_cents) / 1200)
        sinc = zone.interpolation in SINC_MODES
        maximum = MAX_SINC_RATIO if sinc else MAX_PLAYBACK_RATIO
        results.append(ZonePitchRange(zone.name, zone.source, low, high, rate, output_rate,
                                      low < MIN_PLAYBACK_RATIO or high > maximum, high > 1 and not sinc, sinc))
    return tuple(results)
