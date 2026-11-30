"""Portable reusable instrument banks, independent of any performance.

All selections and merges operate on verified immutable PCM. A merge
requires explicit program names, never overwrites a conflicting identity,
and deduplicates only geometry-bound byte-identical sources. Program-local
zone names remain unchanged so deterministic alternate selection survives.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
import zipfile

from .contracts import AudioBuffer
from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_instrument_io import InstrumentProject, encode_bank, parse_bank, MAX_BANK_JSON
from .sample_instrument_model import InstrumentBank, MAX_INSTRUMENT_ASSET_BYTES, MAX_INSTRUMENT_ASSETS, MAX_INSTRUMENTS
from .sample_sequence import SequenceError, _label
from .sample_sequence_bundle import _atomic_publish, _checked_zip_members, _member, _read_local_bytes, _read_member, _validate_container
from .sample_sequence_project import _sha, pcm_bytes

MANIFEST = 'bank.json'
MAX_LIBRARY_BYTES = MAX_INSTRUMENT_ASSET_BYTES + MAX_BANK_JSON + 65536


def _path(index: int) -> str:
    return f'pcm/{index:03d}.f32le'


@dataclass(frozen=True, slots=True)
class BankSelection:
    bank: InstrumentBank
    sources: Mapping[str, AudioBuffer]

    def __post_init__(self):
        if type(self.bank) is not InstrumentBank:
            raise SequenceError('expected instrument bank')
        object.__setattr__(self, 'sources', MappingProxyType(self.bank.bind(self.sources)))

    @property
    def digest(self) -> str:
        return sha256(encode_bank(self.bank)).hexdigest()


@dataclass(frozen=True, slots=True)
class VerifiedBankLibrary:
    selection: BankSelection
    archive_sha256: str
    bytes_read: int

    def summary(self) -> dict:
        bank = self.selection.bank
        return {'protocol': 'sonumio-bank-library-v1', 'bank_sha256': self.selection.digest,
                'archive_sha256': self.archive_sha256, 'bytes_read': self.bytes_read,
                'programs': [p.name for p in bank.programs], 'asset_count': len(bank.assets),
                'pcm_bytes': sum(a.spec.byte_count for a in bank.assets), 'score_included': False,
                'rights_verified': False}


def create_bank_library(selection: BankSelection) -> bytes:
    if type(selection) is not BankSelection:
        raise SequenceError('expected verified bank selection')
    stream = BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        archive.writestr(_member(MANIFEST), encode_bank(selection.bank))
        for i, identity in enumerate(selection.bank.assets):
            archive.writestr(_member(_path(i)), pcm_bytes(selection.sources[identity.name]))
    data = stream.getvalue()
    if len(data) > MAX_LIBRARY_BYTES:
        raise AudioLimitError('bank library exceeds archive budget')
    return data


def verify_bank_library(data: bytes, *, expected_sha256: str | None = None) -> VerifiedBankLibrary:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_LIBRARY_BYTES:
        raise AudioLimitError('invalid bounded bank archive bytes')
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None:
        _sha(expected_sha256)
        if digest != expected_sha256:
            raise AudioIntegrityError('bank library archive digest mismatch')
    try:
        with zipfile.ZipFile(BytesIO(data), 'r', allowZip64=False) as archive:
            entries = _checked_zip_members(archive, kind='bank library', index_name=MANIFEST,
                min_members=2, max_members=MAX_INSTRUMENT_ASSETS+1, max_index_bytes=MAX_BANK_JSON,
                max_payload_bytes=MAX_INSTRUMENT_ASSET_BYTES+MAX_BANK_JSON)
            _validate_container(data, archive)
            manifest = _read_member(archive, entries[MANIFEST], entries[MANIFEST].file_size)
            bank = parse_bank(manifest)
            if encode_bank(bank) != manifest:
                raise AudioFormatError('noncanonical bank library manifest')
            if set(entries) != {MANIFEST, *(_path(i) for i in range(len(bank.assets)))}:
                raise AudioFormatError('unknown or missing bank library member')
            for i, identity in enumerate(bank.assets):
                if entries[_path(i)].file_size != identity.spec.byte_count:
                    raise AudioIntegrityError('bank library asset geometry mismatch')
            sources = {identity.name: identity.decode(_read_member(archive, entries[_path(i)], identity.spec.byte_count))
                       for i, identity in enumerate(bank.assets)}
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, EOFError, RuntimeError) as exc:
        raise AudioFormatError('invalid bank library container') from exc
    return VerifiedBankLibrary(BankSelection(bank, sources), digest, len(data))


def read_bank_library(path: str | Path, *, expected_sha256: str | None = None) -> VerifiedBankLibrary:
    return verify_bank_library(_read_local_bytes(path, MAX_LIBRARY_BYTES), expected_sha256=expected_sha256)


def publish_bank_library(path: str | Path, selection: BankSelection, *, expected_sha256: str | None = None,
                         overwrite: bool = False) -> VerifiedBankLibrary:
    data = create_bank_library(selection)
    verified = verify_bank_library(data, expected_sha256=expected_sha256)
    _atomic_publish(Path(path), data, suffix='.zip', overwrite=overwrite)
    return verified


def select_bank_programs(selection: BankSelection, programs: tuple[str, ...]) -> BankSelection:
    if type(selection) is not BankSelection or type(programs) is not tuple or not 1 <= len(programs) <= MAX_INSTRUMENTS:
        raise SequenceError('expected bounded program selection')
    for name in programs:
        _label(name, 'selected program')
    if len(set(programs)) != len(programs):
        raise SequenceError('duplicate selected program')
    table = {p.name: p for p in selection.bank.programs}
    if set(programs) - set(table):
        raise SequenceError('unknown selected program')
    chosen = tuple(table[name] for name in programs)
    used = {zone.source for p in chosen for zone in p.zones}
    assets = tuple(a for a in selection.bank.assets if a.name in used)
    return BankSelection(InstrumentBank(assets, chosen), {a.name: selection.sources[a.name] for a in assets})


@dataclass(frozen=True, slots=True)
class BankMergeResult:
    selection: BankSelection
    program_map: tuple[tuple[str, str], ...]
    asset_map: tuple[tuple[str, str], ...]
    deduplicated: int

    def summary(self) -> dict:
        return {'protocol': 'sonumio-bank-merge-v1', 'bank_sha256': self.selection.digest,
                'program_map': dict(self.program_map), 'asset_map': dict(self.asset_map),
                'deduplicated_assets': self.deduplicated, 'pcm_modified': False}


def _check_expected(selection: BankSelection, expected: str) -> None:
    _sha(expected)
    if selection.digest != expected:
        raise AudioIntegrityError('bank manifest digest mismatch')


def merge_banks(base: BankSelection, incoming: BankSelection, *, program_names: Mapping[str, str],
                asset_names: Mapping[str, str], expected_base_sha256: str,
                expected_incoming_sha256: str) -> BankMergeResult:
    """Merge selected incoming programs with explicit names and identity guards.

    Asset names are required for every imported dependency, even when the
    exact source can be reused. This avoids silent path/name decisions.
    A matching digest may reuse a base asset under a different name, but a
    supplied name that conflicts with different PCM is always rejected.
    """
    if type(base) is not BankSelection or type(incoming) is not BankSelection:
        raise SequenceError('expected verified banks')
    _check_expected(base, expected_base_sha256)
    _check_expected(incoming, expected_incoming_sha256)
    if not isinstance(program_names, Mapping) or not isinstance(asset_names, Mapping):
        raise SequenceError('expected explicit name maps')
    for names in (program_names, asset_names):
        for old, new in names.items():
            _label(old, 'import name'); _label(new, 'destination name')
        if len(set(names.values())) != len(names):
            raise SequenceError('destination names must be unique')
    chosen = select_bank_programs(incoming, tuple(sorted(program_names)))
    if set(asset_names) != set(chosen.sources):
        raise SequenceError('asset map must cover exactly selected dependencies')
    existing_programs = {p.name for p in base.bank.programs}
    if existing_programs & set(program_names.values()):
        raise SequenceError('destination program already exists')
    assets = {a.name: a for a in base.bank.assets}
    identities = {a.sha256: a.name for a in reversed(sorted(base.bank.assets, key=lambda a: a.name))}
    bound = dict(base.sources)
    actual_names = {}
    reused = 0
    for asset in sorted(chosen.bank.assets, key=lambda a: a.name):
        requested = asset_names[asset.name]
        if requested in assets and assets[requested].sha256 != asset.sha256:
            raise AudioIntegrityError('destination asset name conflicts with different PCM')
        if asset.sha256 in identities:
            actual = requested if requested in assets else identities[asset.sha256]
            reused += 1
        else:
            actual = requested
            assets[actual] = replace(asset, name=actual)
            identities[asset.sha256] = actual
            bound[actual] = chosen.sources[asset.name]
        actual_names[asset.name] = actual
    programs = list(base.bank.programs)
    for p in chosen.bank.programs:
        programs.append(replace(p, name=program_names[p.name], zones=tuple(replace(z, source=actual_names[z.source]) for z in p.zones)))
    result = BankSelection(InstrumentBank(tuple(assets.values()), tuple(programs)), bound)
    return BankMergeResult(result, tuple(sorted(program_names.items())), tuple(sorted(actual_names.items())), reused)


def replace_project_bank(project: InstrumentProject, selection: BankSelection, *, part_programs: Mapping[str, str],
                         expected_project_sha256: str, expected_bank_sha256: str) -> InstrumentProject:
    """Explicitly bind every performance part to a different verified bank."""
    if type(project) is not InstrumentProject or type(selection) is not BankSelection:
        raise SequenceError('expected project and bank')
    _sha(expected_project_sha256)
    if project.sha256 != expected_project_sha256:
        raise AudioIntegrityError('project digest mismatch')
    _check_expected(selection, expected_bank_sha256)
    if not isinstance(part_programs, Mapping) or set(part_programs) != {p.name for p in project.score.parts}:
        raise SequenceError('part map must cover every score part')
    parts = tuple(replace(p, program=part_programs[p.name]) for p in project.score.parts)
    return InstrumentProject(selection.bank, replace(project.score, parts=parts), project.options)
