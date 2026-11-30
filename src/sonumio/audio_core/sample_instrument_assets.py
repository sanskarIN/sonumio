"""Lossless, non-destructive asset management for instrument banks.

Only explicitly verified PCM can be cropped, renamed or deduplicated. Zone
and loop coordinates are translated together. An edit never changes pitch,
source clock, interpolation or recording rights metadata implicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

from .contracts import AudioBuffer
from .errors import AudioIntegrityError
from .sample_instrument_authoring import AuthoredBank
from .sample_instrument_model import InstrumentBank, InstrumentProgram, InstrumentZone
from .sample_sequence import SequenceError, _integer, _label
from .sample_sequence_project import SourceIdentity, _sha


@dataclass(frozen=True, slots=True)
class AssetTransform:
    source: str
    destination: str
    old_sha256: str
    new_sha256: str
    old_frames: int
    new_frames: int
    removed_leading: int
    removed_trailing: int


@dataclass(frozen=True, slots=True)
class InstrumentAssetResult:
    bank: InstrumentBank
    sources: Mapping[str, AudioBuffer]
    transforms: tuple[AssetTransform, ...]

    def as_authored(self) -> AuthoredBank:
        return AuthoredBank(self.bank, self.sources)


def _remap_zone(zone: InstrumentZone, source: str, offset: int) -> InstrumentZone:
    loop = zone.loop
    if loop is not None:
        loop = replace(loop, start=loop.start - offset, stop=loop.stop - offset)
    return replace(zone, source=source, start=zone.start - offset, stop=zone.stop - offset, loop=loop)


def _replace_zones(bank: InstrumentBank, mapping: Mapping[str, tuple[str, int]]) -> tuple[InstrumentProgram, ...]:
    programs = []
    for program in bank.programs:
        zones = []
        for zone in program.zones:
            if zone.source in mapping:
                name, offset = mapping[zone.source]
                zone = _remap_zone(zone, name, offset)
            zones.append(zone)
        programs.append(replace(program, zones=tuple(zones)))
    return tuple(programs)


def trim_unused_pcm(bank: InstrumentBank, sources: Mapping[str, AudioBuffer], *,
                    retain_padding: int = 0, selected: tuple[str, ...] | None = None) -> InstrumentAssetResult:
    """Remove only PCM outside the union's bounding span for each source.

    Internal unused gaps are retained: eliminating them would require a
    segmented remap and could alter interpolation at region boundaries.
    """
    if type(bank) is not InstrumentBank:
        raise SequenceError("expected instrument bank")
    _integer(retain_padding, "retained padding", 0, 192000 * 10)
    bound = bank.bind(sources)
    if selected is None:
        selected = tuple(bound)
    if (type(selected) is not tuple or any(type(name) is not str for name in selected)
            or len(set(selected)) != len(selected) or set(selected) - set(bound)):
        raise SequenceError("invalid selected source names")
    spans: dict[str, tuple[int, int]] = {}
    for program in bank.programs:
        for zone in program.zones:
            old = spans.get(zone.source)
            spans[zone.source] = (zone.start, zone.stop) if old is None else (min(zone.start, old[0]), max(zone.stop, old[1]))
    assets, transforms, mapping = [], [], {}
    for identity in bank.assets:
        source = identity.name
        if source not in selected:
            assets.append(identity)
            continue
        start, stop = spans[source]
        start, stop = max(0, start - retain_padding), min(identity.frames, stop + retain_padding)
        if start == 0 and stop == identity.frames:
            assets.append(identity)
            continue
        audio = bound[source].sliced(start, stop)
        new = SourceIdentity.from_audio(source, audio)
        bound[source] = audio
        mapping[source] = (source, start)
        transforms.append(AssetTransform(source, source, identity.sha256, new.sha256,
                                         identity.frames, new.frames, start, identity.frames - stop))
        assets.append(new)
    return InstrumentAssetResult(InstrumentBank(tuple(assets), _replace_zones(bank, mapping)),
                                 MappingProxyType(bound), tuple(transforms))


def rename_instrument_asset(bank: InstrumentBank, sources: Mapping[str, AudioBuffer], source: str,
                            destination: str, *, expected_sha256: str) -> InstrumentAssetResult:
    if type(bank) is not InstrumentBank:
        raise SequenceError("expected instrument bank")
    _label(source, "source name")
    _label(destination, "destination name")
    _sha(expected_sha256)
    bound = bank.bind(sources)
    if source not in bound or destination in bound:
        raise SequenceError("missing source or existing destination")
    old = next(asset for asset in bank.assets if asset.name == source)
    if old.sha256 != expected_sha256:
        raise AudioIntegrityError("asset rename checksum mismatch")
    audio = bound.pop(source)
    bound[destination] = audio
    new = SourceIdentity.from_audio(destination, audio)
    if new.sha256 != old.sha256:
        raise AudioIntegrityError("renaming changed PCM identity")
    assets = tuple(new if asset.name == source else asset for asset in bank.assets)
    programs = _replace_zones(bank, {source: (destination, 0)})
    transform = AssetTransform(source, destination, old.sha256, new.sha256, old.frames, new.frames, 0, 0)
    return InstrumentAssetResult(InstrumentBank(assets, programs), MappingProxyType(bound), (transform,))


def deduplicate_instrument_assets(bank: InstrumentBank, sources: Mapping[str, AudioBuffer]) -> InstrumentAssetResult:
    """Use the lexicographically smallest name for each exact PCM identity.

    A digest includes clock and geometry, so identical array values at
    different sample rates are deliberately not deduplicated.
    """
    if type(bank) is not InstrumentBank:
        raise SequenceError("expected instrument bank")
    bound = bank.bind(sources)
    representatives: dict[str, SourceIdentity] = {}
    mapping, transforms = {}, []
    for identity in sorted(bank.assets, key=lambda asset: asset.name):
        existing = representatives.get(identity.sha256)
        if existing is None:
            representatives[identity.sha256] = identity
            continue
        mapping[identity.name] = (existing.name, 0)
        del bound[identity.name]
        transforms.append(AssetTransform(identity.name, existing.name, identity.sha256, existing.sha256,
                                         identity.frames, existing.frames, 0, 0))
    assets = tuple(asset for asset in bank.assets if asset.name not in mapping)
    return InstrumentAssetResult(InstrumentBank(assets, _replace_zones(bank, mapping)),
                                 MappingProxyType(bound), tuple(transforms))
