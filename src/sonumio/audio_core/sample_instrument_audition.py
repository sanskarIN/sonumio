"""Render reproducible keyboard/velocity probe matrices for verified banks.

A probe is a real note in an editable instrument score, not an approximation
based on zone metadata. The compiler retains its deterministic round-robin
state across notes. Each probe has a disjoint measurement region; preflight
rejects voices that would leak into another probe. Reports describe numerical
PCM behavior only, not instrument realism or listening quality.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .errors import AudioIntegrityError, AudioLimitError
from .sample_instrument_io import InstrumentProject
from .sample_instrument_library import BankSelection, select_bank_programs
from .sample_instrument_model import (
    InstrumentNote, InstrumentPart, InstrumentRenderOptions, InstrumentScore,
    MAX_INSTRUMENTS,
)
from .sample_instrument_render import PreparedInstrument
from .sample_sequence import (
    MAX_TICKS, SequenceError, TempoMap, TempoPoint, _integer, _label, _number, _tuple,
)
from .sample_sequence_io import _array, _object
from .sample_sequence_preview import FrameRegion
from .sample_sequence_project import _decode, _json, _sha

FORMAT = 'sonumio-instrument-audition-v1'
MAX_PLAN_BYTES = 128 * 1024
MAX_PROBES = 512
MAX_PROBE_SECONDS = 20
MAX_AUDITION_WORK = 180_000_000
MAX_REPORT_BYTES = 4 * 1024 * 1024
ANALYSIS_BLOCK = 4096


@dataclass(frozen=True, slots=True)
class ProbeGrid:
    program: str
    keys: tuple[int, ...]
    velocities: tuple[int, ...]
    repetitions: int = 1

    def __post_init__(self):
        _label(self.program, 'probe program')
        for values, name, low in ((self.keys, 'keys', 0), (self.velocities, 'velocities', 1)):
            if type(values) is not tuple or not 1 <= len(values) <= 128:
                raise SequenceError(f'expected bounded probe {name}')
            for value in values:
                _integer(value, f'probe {name}', low, 127)
            if tuple(sorted(set(values))) != values:
                raise SequenceError(f'probe {name} must strictly increase')
        _integer(self.repetitions, 'probe repetitions', 1, 32)
        if self.count > MAX_PROBES:
            raise AudioLimitError('probe grid exceeds trial count budget')

    @property
    def count(self):
        return len(self.keys) * len(self.velocities) * self.repetitions


@dataclass(frozen=True, slots=True)
class ProbeLimits:
    """Explicit numerical thresholds, applied to each complete trial."""
    require_mapped: bool = True
    minimum_peak: float = 0.0001
    maximum_peak: float = 1.
    maximum_dc: float | None = None
    maximum_step: float | None = None
    maximum_tail_peak: float | None = None
    maximum_onset_frames: int | None = None
    activity_threshold: float = 0.0001

    def __post_init__(self):
        if type(self.require_mapped) is not bool:
            raise SequenceError('require_mapped must be Boolean')
        _number(self.minimum_peak, 'minimum probe peak', 0, 2)
        _number(self.maximum_peak, 'maximum probe peak', self.minimum_peak, 32)
        _number(self.activity_threshold, 'probe activity threshold', 1e-9, 1)
        for name in ('maximum_dc', 'maximum_step', 'maximum_tail_peak'):
            value = getattr(self, name)
            if value is not None:
                _number(value, name, 0, 32)
        if self.maximum_onset_frames is not None:
            _integer(self.maximum_onset_frames, 'maximum onset frames', 0, 192000 * MAX_PROBE_SECONDS)


@dataclass(frozen=True, slots=True)
class AuditionPlan:
    bank_sha256: str
    grids: tuple[ProbeGrid, ...]
    sample_rate: int = 24000
    channels: int = 2
    master_gain: float = .5
    ppq: int = 960
    milli_bpm: int = 120000
    gate_ticks: int = 480
    rest_ticks: int = 480
    final_check_ticks: int = 120
    limits: ProbeLimits = ProbeLimits()

    def __post_init__(self):
        _sha(self.bank_sha256)
        _tuple(self.grids, ProbeGrid, 'probe grids', 1, MAX_INSTRUMENTS)
        if len({g.program for g in self.grids}) != len(self.grids):
            raise SequenceError('probe programs must be unique')
        if self.count > MAX_PROBES:
            raise AudioLimitError('combined probe count exceeds budget')
        InstrumentRenderOptions(self.sample_rate, self.channels, self.master_gain, True)
        TempoMap(self.ppq, (TempoPoint(0, self.milli_bpm),))
        _integer(self.gate_ticks, 'probe gate ticks', 1, MAX_TICKS)
        _integer(self.rest_ticks, 'probe rest ticks', 1, MAX_TICKS)
        _integer(self.final_check_ticks, 'probe final check ticks', 1, self.rest_ticks)
        if self.count * self.slot_ticks > MAX_TICKS:
            raise AudioLimitError('probe timeline exceeds tick budget')
        if type(self.limits) is not ProbeLimits:
            raise SequenceError('expected probe limits')
        if self.clock.frame(self.slot_ticks) > self.sample_rate * MAX_PROBE_SECONDS:
            raise AudioLimitError('individual probe exceeds duration budget')
        if self.clock.frame(self.count * self.slot_ticks) > self.sample_rate * 120:
            raise AudioLimitError('probe timeline exceeds offline duration budget')

    @property
    def count(self):
        return sum(g.count for g in self.grids)

    @property
    def slot_ticks(self):
        return self.gate_ticks + self.rest_ticks

    @property
    def tempo(self):
        return TempoMap(self.ppq, (TempoPoint(0, self.milli_bpm),))

    @property
    def clock(self):
        return self.tempo.clock(self.sample_rate)

    def encode(self):
        raw = _json({'format': FORMAT, **asdict(self)})
        if len(raw) > MAX_PLAN_BYTES:
            raise AudioLimitError('audition plan exceeds JSON budget')
        return raw

    @property
    def digest(self):
        return sha256(self.encode()).hexdigest()


def parse_audition_plan(data: bytes) -> AuditionPlan:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PLAN_BYTES:
        raise AudioLimitError('invalid bounded audition plan bytes')
    required = {'format', 'bank_sha256', 'grids'}
    row = dict(_object(_decode(data), required, set(AuditionPlan.__dataclass_fields__) - required, 'audition plan'))
    if row.pop('format') != FORMAT:
        raise SequenceError('unsupported audition plan')
    grids = []
    for item in _array(row.pop('grids'), MAX_INSTRUMENTS, 'probe grids'):
        grid = dict(_object(item, {'program', 'keys', 'velocities'}, {'repetitions'}, 'probe grid'))
        for name in ('keys', 'velocities'):
            grid[name] = tuple(_array(grid[name], 128, name))
        grids.append(ProbeGrid(**grid))
    row['grids'] = tuple(grids)
    row['limits'] = ProbeLimits(**_object(row.get('limits', {}), set(), set(ProbeLimits.__dataclass_fields__), 'probe limits'))
    return AuditionPlan(**row)


@dataclass(frozen=True, slots=True)
class ProbeTrial:
    note: str
    program: str
    key: int
    velocity: int
    repetition: int
    start: int
    note_off: int
    final_check: int
    stop: int

    def __post_init__(self):
        if not 0 <= self.start < self.note_off <= self.final_check < self.stop:
            raise SequenceError('probe phase collapsed on output clock')

    @property
    def region(self):
        return FrameRegion(self.start, self.stop)


@dataclass(frozen=True, slots=True)
class PreparedAudition:
    plan: AuditionPlan
    project: InstrumentProject
    sources: Mapping
    trials: tuple[ProbeTrial, ...]
    prepared: PreparedInstrument
    work_units: int

    def summary(self, *, include_trials=False):
        return {'protocol': 'sonumio-audition-preflight-v1', 'bank_sha256': self.plan.bank_sha256,
                'plan_sha256': self.plan.digest, 'project_sha256': self.project.sha256,
                'probe_count': len(self.trials), 'frames': self.prepared.compiled.frames,
                'sample_rate': self.plan.sample_rate, 'channels': self.plan.channels,
                'work_units': self.work_units, 'unmapped': list(self.prepared.compiled.unmapped_notes),
                'trials': [asdict(t) for t in self.trials] if include_trials else None,
                'round_robin_reset_between_trials': False, 'isolated_regions': True}


def prepare_audition(selection: BankSelection, plan: AuditionPlan) -> PreparedAudition:
    if type(selection) is not BankSelection or type(plan) is not AuditionPlan:
        raise SequenceError('expected verified bank and audition plan')
    if selection.digest != plan.bank_sha256:
        raise AudioIntegrityError('audition bank digest mismatch')
    chosen = select_bank_programs(selection, tuple(g.program for g in plan.grids))
    clock = plan.clock
    notes = []
    parts = []
    trials = []
    for index, grid in enumerate(plan.grids):
        part = f'probe-part-{index:02d}'
        parts.append(InstrumentPart(part, grid.program))
        for key in grid.keys:
            for velocity in grid.velocities:
                for repetition in range(grid.repetitions):
                    trial_index = len(trials)
                    name = f'probe-{trial_index:04d}'
                    start = trial_index * plan.slot_ticks
                    off = start + plan.gate_ticks
                    stop = start + plan.slot_ticks
                    notes.append(InstrumentNote(name, part, start, off, key, velocity))
                    trials.append(ProbeTrial(name, grid.program, key, velocity, repetition,
                        clock.frame(start), clock.frame(off), clock.frame(stop - plan.final_check_ticks), clock.frame(stop)))
    options = InstrumentRenderOptions(plan.sample_rate, plan.channels, plan.master_gain, True)
    score = InstrumentScore(plan.tempo, len(trials) * plan.slot_ticks, tuple(parts), tuple(notes))
    project = InstrumentProject(chosen.bank, score, options)
    prepared = PreparedInstrument(project.bank, score, chosen.sources, options)
    by_name = {t.note: t for t in trials}
    for voice in prepared.compiled.voices:
        trial = by_name[voice.note]
        if voice.start < trial.start or voice.stop > trial.stop:
            raise SequenceError(f'probe {trial.note} has a voice crossing its isolated region; increase rest ticks')
        if voice.choke_start is not None and voice.choke_start >= trial.stop:
            raise SequenceError('probe isolation would depend on a later note choke')
    total = 0
    # Each trial is rendered independently, so repeated region setup and
    # voice-index traversal must be included in the total work estimate.
    for trial in trials:
        total += prepared.estimate_work(trial.region, block_frames=ANALYSIS_BLOCK)
        if total > MAX_AUDITION_WORK:
            raise AudioLimitError('combined audition render exceeds work budget')
    return PreparedAudition(plan, project, MappingProxyType(dict(chosen.sources)), tuple(trials), prepared, total)


@dataclass(frozen=True, slots=True)
class PhaseMetrics:
    frames: int
    peak: float
    rms: float
    channel_dc: tuple[float, ...]
    active_frames: int
    overrange_samples: int


class PhaseAccumulator:
    """Fixed-clock reductions for a single measurement phase."""

    def __init__(self, channels: int, threshold: float):
        self.channels = channels
        self.threshold = threshold
        self.frames = 0
        self.peak = 0.
        self.squares = np.zeros(channels, dtype=np.float64)
        self.sums = np.zeros(channels, dtype=np.float64)
        self.active = 0
        self.overrange = 0

    def push(self, samples: np.ndarray):
        if samples.shape[1] == 0:
            return
        data = samples.astype(np.float64)
        magnitude = np.abs(data)
        self.frames += data.shape[1]
        self.peak = max(self.peak, float(magnitude.max()))
        self.squares += np.sum(data * data, axis=1)
        self.sums += np.sum(data, axis=1)
        self.active += int(np.count_nonzero(np.max(magnitude, axis=0) >= self.threshold))
        self.overrange += int(np.count_nonzero(magnitude > 1.))

    def finish(self):
        if not self.frames:
            raise AudioIntegrityError('empty audition phase')
        return PhaseMetrics(self.frames, self.peak, math.sqrt(float(np.sum(self.squares)) / (self.channels * self.frames)),
            tuple(float(x) for x in self.sums / self.frames), self.active, self.overrange)


@dataclass(frozen=True, slots=True)
class ProbeMetrics:
    trial: ProbeTrial
    zones: tuple[str, ...]
    release_zones: tuple[str, ...]
    unmapped: bool
    full: PhaseMetrics
    held: PhaseMetrics
    release: PhaseMetrics
    final: PhaseMetrics
    first_active_frame: int | None
    last_active_frame: int | None
    maximum_adjacent_step: float
    pcm_sha256: str
    findings: tuple[str, ...]

    @property
    def passed(self):
        return not self.findings

    def summary(self):
        return {**asdict(self), 'passed': self.passed}


def _findings(limits, *, unmapped, full, final, first, step):
    failures = []
    if limits.require_mapped and unmapped:
        failures.append('unmapped')
    if full.peak < limits.minimum_peak:
        failures.append('minimum-peak')
    if full.peak > limits.maximum_peak:
        failures.append('maximum-peak')
    if limits.maximum_dc is not None and max(abs(v) for v in full.channel_dc) > limits.maximum_dc:
        failures.append('maximum-dc')
    if limits.maximum_step is not None and step > limits.maximum_step:
        failures.append('maximum-adjacent-step')
    if limits.maximum_tail_peak is not None and final.peak > limits.maximum_tail_peak:
        failures.append('maximum-final-peak')
    if limits.maximum_onset_frames is not None and (first is None or first > limits.maximum_onset_frames):
        failures.append('maximum-onset')
    return tuple(failures)


def _measure_trial(audition, trial, voices, unmapped):
    channels = audition.plan.channels
    threshold = audition.plan.limits.activity_threshold
    bounds = ((trial.start, trial.stop), (trial.start, trial.note_off),
              (trial.note_off, trial.stop), (trial.final_check, trial.stop))
    accumulators = [PhaseAccumulator(channels, threshold) for _ in bounds]
    previous = None
    step = 0.
    first = last = None
    position = trial.start
    digest = sha256(b'sonumio-audition-frame-major-f32-v1\0')
    digest.update(audition.plan.sample_rate.to_bytes(4, 'little'))
    digest.update(channels.to_bytes(2, 'little'))
    digest.update(trial.region.frames.to_bytes(8, 'little'))
    for block in audition.prepared.iter_blocks(trial.region, block_frames=ANALYSIS_BLOCK):
        packet = block.master
        if packet.start_frame != position or packet.stop_frame > trial.stop:
            raise AudioIntegrityError('audition packets are not contiguous')
        samples = packet.samples
        digest.update(np.ascontiguousarray(samples.T, dtype='<f4').tobytes())
        for meter, (begin, end) in zip(accumulators, bounds):
            lo, hi = max(begin, position), min(end, packet.stop_frame)
            if lo < hi:
                meter.push(samples[:, lo-position:hi-position])
        data = samples.astype(np.float64)
        if previous is not None:
            step = max(step, float(np.max(np.abs(data[:, 0] - previous))))
        if data.shape[1] > 1:
            step = max(step, float(np.max(np.abs(np.diff(data, axis=1)))))
        previous = data[:, -1].copy()
        active = np.flatnonzero(np.max(np.abs(data), axis=0) >= threshold)
        if len(active):
            if first is None:
                first = position - trial.start + int(active[0])
            last = position - trial.start + int(active[-1])
        position = packet.stop_frame
    if position != trial.stop:
        raise AudioIntegrityError('incomplete audition measurement')
    full, held, release, final = (meter.finish() for meter in accumulators)
    findings = _findings(audition.plan.limits, unmapped=unmapped, full=full, final=final, first=first, step=step)
    return ProbeMetrics(trial, tuple(v.zone.name for v in voices if v.zone.trigger == 'attack'),
                        tuple(v.zone.name for v in voices if v.zone.trigger == 'release'),
                        unmapped, full, held, release, final, first, last, step, digest.hexdigest(), findings)


@dataclass(frozen=True, slots=True)
class ProbeGroupReport:
    program: str
    key: int
    velocity: int
    repetitions: int
    passed: int
    observed_attack_zones: tuple[str, ...]
    observed_release_zones: tuple[str, ...]
    distinct_pcm: int
    minimum_rms: float
    maximum_rms: float


@dataclass(frozen=True, slots=True)
class AuditionReport:
    plan_sha256: str
    project_sha256: str
    bank_sha256: str
    sample_rate: int
    channels: int
    probes: tuple[ProbeMetrics, ...]
    groups: tuple[ProbeGroupReport, ...]

    @property
    def passed(self):
        return all(p.passed for p in self.probes)

    def summary(self, *, include_probes=False):
        counts = {}
        for probe in self.probes:
            for finding in probe.findings:
                counts[finding] = counts.get(finding, 0) + 1
        return {'protocol': 'sonumio-audition-report-v1', 'plan_sha256': self.plan_sha256,
                'project_sha256': self.project_sha256, 'bank_sha256': self.bank_sha256,
                'sample_rate': self.sample_rate, 'channels': self.channels, 'passed': self.passed,
                'probe_count': len(self.probes), 'failed_probes': sum(not p.passed for p in self.probes),
                'findings': counts, 'groups': [asdict(g) for g in self.groups],
                'probes': [p.summary() for p in self.probes] if include_probes else None,
                'pcm_hash_protocol': 'sonumio-audition-frame-major-f32-v1',
                'true_peak_measured': False, 'perceptual_quality_verified': False,
                'rights_verified': False}

    def encode(self):
        data = _json(self.summary(include_probes=True))
        if len(data) > MAX_REPORT_BYTES:
            raise AudioLimitError('audition report exceeds byte budget')
        return data

    @property
    def digest(self):
        return sha256(self.encode()).hexdigest()


def inspect_audition(audition: PreparedAudition) -> AuditionReport:
    if type(audition) is not PreparedAudition:
        raise SequenceError('expected prepared audition')
    by_note = {trial.note: [] for trial in audition.trials}
    for voice in audition.prepared.compiled.voices:
        by_note[voice.note].append(voice)
    unmapped = set(audition.prepared.compiled.unmapped_notes)
    rows = tuple(_measure_trial(audition, trial, by_note[trial.note], trial.note in unmapped) for trial in audition.trials)
    groups = {}
    for row in rows:
        key = row.trial.program, row.trial.key, row.trial.velocity
        groups.setdefault(key, []).append(row)
    summaries = []
    for (program, key, velocity), members in groups.items():
        summaries.append(ProbeGroupReport(program, key, velocity, len(members), sum(m.passed for m in members),
            tuple(sorted({zone for m in members for zone in m.zones})),
            tuple(sorted({zone for m in members for zone in m.release_zones})),
            len({m.pcm_sha256 for m in members}), min(m.full.rms for m in members), max(m.full.rms for m in members)))
    return AuditionReport(audition.plan.digest, audition.project.sha256, audition.plan.bank_sha256,
                          audition.plan.sample_rate, audition.plan.channels, rows, tuple(summaries))
