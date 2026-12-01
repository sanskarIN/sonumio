"""Sample-clock metronome for meter-aware scores and offline audition.

Clicks are original analytic sine bursts, not sampled recordings or model
outputs. Scheduling uses the existing exact rational tempo clock. A regional
render retains the phase and envelope of clicks that started before the
region, so independently rendered adjacent regions join without a seam.
There is no real-time hardware scheduling or perceptual loudness claim.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .contracts import AudioBuffer, AudioSpec, AudioLayout, make_buffer
from .errors import AudioContractError, AudioLimitError
from .sample_musical_grid import GridScore
from .sample_sequence import SequenceError, _integer, _number
from .sample_sequence_preview import FrameRegion, SignalStats, signal_stats
from .sample_sequence_project import _decode, _json
from .sample_sequence_io import _object

MAX_CLICKS = 16384
MAX_RENDER_SAMPLES = 8_000_000
MAX_CLICK_WORK = 12_000_000
MAX_CLICK_POLYPHONY = 64
CLICK_FORMAT = "sonumio-metronome-options-v1"
MAX_OPTIONS_BYTES = 8192


@dataclass(frozen=True, slots=True)
class ClickTone:
    frequency_hz: float
    gain: float
    duration_ms: int

    def __post_init__(self) -> None:
        _number(self.frequency_hz, "click frequency", 20, 10000)
        _number(self.gain, "click gain", 0, 1)
        _integer(self.duration_ms, "click duration milliseconds", 1, 250)

    def frames(self, sample_rate: int) -> int:
        return max(1, (self.duration_ms * sample_rate + 500) // 1000)


@dataclass(frozen=True, slots=True)
class MetronomeOptions:
    subdivision: int = 1
    downbeat: ClickTone = ClickTone(1600, .5, 35)
    beat: ClickTone = ClickTone(1000, .3, 25)
    subbeat: ClickTone = ClickTone(700, .15, 15)
    channels: int = 1
    gain: float = 1.

    def __post_init__(self) -> None:
        _integer(self.subdivision, "click subdivision", 1, 32)
        _integer(self.channels, "click channels", 1, 2)
        _number(self.gain, "click master gain", 0, 1)
        if any(type(tone) is not ClickTone for tone in (self.downbeat, self.beat, self.subbeat)):
            raise SequenceError("expected explicit click tones")

    def tone(self, kind: str) -> ClickTone:
        if kind == "downbeat":
            return self.downbeat
        if kind == "beat":
            return self.beat
        if kind == "subbeat":
            return self.subbeat
        raise SequenceError("unknown click kind")


def encode_metronome_options(options: MetronomeOptions) -> bytes:
    if type(options) is not MetronomeOptions:
        raise SequenceError("expected MetronomeOptions")
    return _json({"format": CLICK_FORMAT, **asdict(options)})


def parse_metronome_options(data: bytes) -> MetronomeOptions:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_OPTIONS_BYTES:
        raise SequenceError("invalid bounded metronome options bytes")
    obj = _object(_decode(data), {"format"}, {"subdivision", "downbeat", "beat", "subbeat", "channels", "gain"}, "metronome options")
    if obj.pop("format") != CLICK_FORMAT:
        raise SequenceError("unsupported metronome options format")
    for key in ("downbeat", "beat", "subbeat"):
        if key in obj:
            obj[key] = ClickTone(**_object(obj[key], {"frequency_hz", "gain", "duration_ms"}, set(), key))
    return MetronomeOptions(**obj)


@dataclass(frozen=True, slots=True)
class ClickEvent:
    bar: int
    beat: int
    subdivision: int
    tick: int
    start_frame: int
    stop_frame: int
    kind: str


@dataclass(frozen=True, slots=True)
class ClickSchedule:
    sample_rate: int
    total_frames: int
    events: tuple[ClickEvent, ...]
    options: MetronomeOptions
    max_polyphony: int
    score_sha256: str

    def as_dict(self, *, include_events: bool = False) -> dict:
        result = {"protocol": "sonumio-click-schedule-v1", "sample_rate": self.sample_rate,
                  "total_frames": self.total_frames, "click_count": len(self.events),
                  "max_polyphony": self.max_polyphony, "score_sha256": self.score_sha256,
                  "options": asdict(self.options), "hardware_playback": False,
                  "end_tails_truncated": True}
        if include_events:
            result["events"] = [asdict(event) for event in self.events]
        return result


def compile_metronome(score: GridScore, sample_rate: int,
                      options: MetronomeOptions = MetronomeOptions()) -> ClickSchedule:
    from .sample_musical_grid import encode_grid_score
    if type(score) is not GridScore or type(options) is not MetronomeOptions:
        raise SequenceError("expected score and metronome options")
    plan = score.compile()
    clock = plan.tempo.clock(sample_rate)
    total = clock.frame(plan.length_ticks)
    AudioSpec(sample_rate, AudioLayout.for_channels(options.channels), total)
    for tone in (options.downbeat, options.beat, options.subbeat):
        if tone.frequency_hz >= sample_rate / 2:
            raise SequenceError("click frequency must be below Nyquist")
    # Check maximum event count using meter segments before materializing bars.
    expected = 0
    for i, change in enumerate(score.meter.changes):
        end = score.meter.changes[i+1].bar if i+1 < len(score.meter.changes) else score.bars+1
        expected += (end-change.bar) * change.numerator * options.subdivision
        if change.beat_ticks(score.meter.ppq) % options.subdivision:
            raise SequenceError("click subdivision is not exactly representable at score PPQ")
    if expected > MAX_CLICKS:
        raise AudioLimitError("metronome exceeds click count budget")
    meter = score.meter.clock()
    events = []
    work = 0
    edges = []
    for bar in range(1, score.bars+1):
        change = meter.meter_at_bar(bar)
        for beat in range(1, change.numerator+1):
            for sub in range(options.subdivision):
                tick = meter.subdivision_tick(bar, beat, options.subdivision, sub)
                start = clock.frame(tick)
                if start >= total:
                    raise SequenceError("click rounds outside score frame extent")
                kind = "subbeat" if sub else ("downbeat" if beat == 1 else "beat")
                stop = min(total, start + options.tone(kind).frames(sample_rate))
                events.append(ClickEvent(bar, beat, sub, tick, start, stop, kind))
                work += stop-start
                if work * options.channels > MAX_CLICK_WORK:
                    raise AudioLimitError("metronome exceeds click sample work budget")
                edges.extend(((start,1),(stop,-1)))
    active = peak = 0
    for _, delta in sorted(edges):
        active += delta
        peak = max(peak, active)
        if peak > MAX_CLICK_POLYPHONY:
            raise AudioLimitError("metronome exceeds overlapping click budget")
    return ClickSchedule(sample_rate, total, tuple(events), options, peak,
                         sha256(encode_grid_score(score)).hexdigest())


def _click_samples(tone: ClickTone, sample_rate: int, start: int, stop: int) -> np.ndarray:
    """Hann-window sine burst evaluated in the event's absolute local phase."""
    n = tone.frames(sample_rate)
    if n == 1:
        return np.zeros(stop-start, dtype=np.float64)
    indices = np.arange(start, stop, dtype=np.float64)
    window = np.sin(np.pi * indices / (n-1)) ** 2
    values = tone.gain * window * np.sin((2 * np.pi * tone.frequency_hz / sample_rate) * indices)
    values[indices == n-1] = 0.
    return values


@dataclass(frozen=True, slots=True)
class ClickRender:
    audio: AudioBuffer
    region: FrameRegion
    overlapping_events: int
    stats: SignalStats
    score_sha256: str

    def as_dict(self) -> dict:
        return {"protocol": "sonumio-click-render-v1", "region": asdict(self.region),
                "overlapping_events": self.overlapping_events, "signal": asdict(self.stats),
                "score_sha256": self.score_sha256,
                "pcm_sha256": sha256(self.audio.samples.astype('<f4',copy=False).tobytes()).hexdigest(),
                "hardware_playback": False, "normalized": False}


class PreparedMetronome:
    """A precompiled click schedule reusable for editor-sized frame regions."""

    def __init__(self, score: GridScore, sample_rate: int,
                 options: MetronomeOptions = MetronomeOptions()) -> None:
        self.schedule = compile_metronome(score, sample_rate, options)
        self._starts = tuple(event.start_frame for event in self.schedule.events)
        self._max_duration = max(tone.frames(sample_rate) for tone in
                                 (options.downbeat, options.beat, options.subbeat))

    def render(self, region: FrameRegion | None = None) -> ClickRender:
        schedule = self.schedule
        options = schedule.options
        region = FrameRegion(0,schedule.total_frames) if region is None else region
        if type(region) is not FrameRegion or region.stop > schedule.total_frames:
            raise SequenceError("click region outside score")
        if region.frames * options.channels > MAX_RENDER_SAMPLES:
            raise AudioLimitError("metronome render exceeds PCM sample budget")
        start = bisect_left(self._starts, max(0,region.start-self._max_duration+1))
        end = bisect_left(self._starts, region.stop)
        output = np.zeros(region.frames,dtype=np.float64)
        active = 0
        for event in schedule.events[start:end]:
            intersection = region.intersection(event.start_frame,event.stop_frame)
            if intersection is None:
                continue
            a,b = intersection
            output[a-region.start:b-region.start] += _click_samples(
                options.tone(event.kind),schedule.sample_rate,a-event.start_frame,b-event.start_frame)
            active += 1
        audio = make_buffer(np.tile((output*options.gain).astype(np.float32),(options.channels,1)),
                            schedule.sample_rate,source_note="original analytic metronome")
        return ClickRender(audio,region,active,signal_stats(audio),schedule.score_sha256)

    def blocks(self, region: FrameRegion, block_frames: int):
        if type(region) is not FrameRegion or region.stop > self.schedule.total_frames:
            raise SequenceError("click region outside score")
        _integer(block_frames,"metronome block frames",1,65536)
        for start in range(region.start,region.stop,block_frames):
            yield self.render(FrameRegion(start,min(region.stop,start+block_frames)))


def mix_metronome(audio: AudioBuffer, click: ClickRender, *, audio_gain: float = 1.,
                  click_gain: float = 1., allow_overrange: bool = False) -> AudioBuffer:
    """Explicit audition mix; never silently clip or normalize either signal."""
    if not isinstance(audio, AudioBuffer) or type(click) is not ClickRender:
        raise AudioContractError("expected audio buffer and rendered click")
    _number(audio_gain,"audition audio gain",0,1)
    _number(click_gain,"audition click gain",0,1)
    if type(allow_overrange) is not bool:
        raise AudioContractError("allow_overrange must be boolean")
    if audio.sample_rate != click.audio.sample_rate or audio.frames != click.audio.frames:
        raise AudioContractError("audition click must match audio clock and frames")
    if click.audio.channels not in (1,audio.channels) or audio.channels not in (1,2):
        raise AudioContractError("unsupported audition channel topology")
    if audio.frames * audio.channels > MAX_RENDER_SAMPLES:
        raise AudioLimitError("audition mix exceeds PCM sample budget")
    mixed = audio.samples.astype(np.float64)*audio_gain + click.audio.samples.astype(np.float64)*click_gain
    if not np.isfinite(mixed).all() or np.max(np.abs(mixed)) > np.finfo(np.float32).max:
        raise AudioLimitError("audition mix exceeds finite float32 range")
    if not allow_overrange and np.max(np.abs(mixed)) > 1.:
        raise AudioContractError("audition mix exceeds normalized PCM; reduce gains")
    return make_buffer(mixed.astype(np.float32),audio.sample_rate,layout=audio.spec.layout,
                       source_note="offline metronome audition mix")
