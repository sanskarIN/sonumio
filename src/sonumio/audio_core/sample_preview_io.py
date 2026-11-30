"""Strict JSON interchange for absolute-clock preview and automation options."""
from __future__ import annotations

from dataclasses import asdict

from .sample_sequence import SequenceError
from .sample_sequence_io import _array, _object
from .sample_sequence_project import _decode, _json
from .sample_sequence_preview import (
    MAX_GAIN_POINTS, MAX_TRACKS, FrameRegion, GainCurve, GainPoint,
    PreviewOptions, TrackControl,
)

PREVIEW_FORMAT = "sonumio-preview-options-v1"
MAX_PREVIEW_JSON = 1024 * 1024


def parse_curve(raw: object) -> GainCurve | None:
    if raw is None:
        return None
    obj = _object(raw, {"points"}, {"mode"}, "gain curve")
    points = tuple(GainPoint(**_object(item, {"frame", "gain"}, set(), "gain point"))
                   for item in _array(obj["points"], MAX_GAIN_POINTS, "gain points"))
    return GainCurve(points, obj.get("mode", "linear"))


def _parse_control(raw: object) -> TrackControl:
    obj = _object(raw, {"track"}, {"mute", "solo", "gain", "curve"}, "track control")
    return TrackControl(**{**obj, "curve": parse_curve(obj.get("curve"))})


def preview_options_object(options: PreviewOptions) -> dict:
    if type(options) is not PreviewOptions:
        raise SequenceError("expected PreviewOptions")
    return {"format": PREVIEW_FORMAT, **asdict(options)}


def parse_preview_object(raw: object) -> PreviewOptions:
    obj = _object(raw, {"format", "region"}, {"controls", "master_curve", "retain_stems"}, "preview options")
    if obj["format"] != PREVIEW_FORMAT:
        raise SequenceError("unsupported preview options format")
    region = FrameRegion(**_object(obj["region"], {"start", "stop"}, set(), "frame region"))
    controls = tuple(_parse_control(item) for item in _array(obj.get("controls", []), MAX_TRACKS, "track controls"))
    return PreviewOptions(region, controls, parse_curve(obj.get("master_curve")), obj.get("retain_stems", False))


def encode_preview_options(options: PreviewOptions) -> bytes:
    data = _json(preview_options_object(options))
    if len(data) > MAX_PREVIEW_JSON:
        raise SequenceError("preview options exceed JSON byte budget")
    return data


def parse_preview_options(data: bytes) -> PreviewOptions:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_PREVIEW_JSON:
        raise SequenceError("preview options exceed JSON byte budget or are empty")
    return parse_preview_object(_decode(data))
