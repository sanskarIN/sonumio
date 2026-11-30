"""Strict bounded SFZ text inspection with explicit, inert sample tokens.

This is a supported subset, not a complete SFZ compiler. No includes,
macros, executable content, absolute paths or implicit file access are
supported. Paths in source documents are normalized *identifiers* only;
callers independently bind verified local PCM to those identifiers.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re
from types import MappingProxyType
from typing import Mapping

from .errors import AudioFormatError, AudioLimitError
from .sample_sequence import SequenceError, _integer

MAX_SFZ_BYTES = 512 * 1024
MAX_SFZ_TOKENS = 16384
MAX_SFZ_REGIONS = 1024
MAX_SFZ_OPCODES = 128
MAX_SFZ_VALUE = 512
MAX_SAMPLE_TOKEN = 256
_HEADER = re.compile(r'<([A-Za-z][A-Za-z0-9_]{0,23})>')
_OPCODE = re.compile(r'([A-Za-z_][A-Za-z0-9_]{0,47})[ \t]*=')
_HEADERS = {'control', 'global', 'master', 'group', 'region'}


def sample_token(value: str, *, prefix: str = '') -> str:
    """Canonical opaque token; never resolve it against a working directory."""
    if type(value) is not str or type(prefix) is not str:
        raise SequenceError('sample token must be text')
    raw = prefix + value
    if not 1 <= len(raw) <= MAX_SAMPLE_TOKEN:
        raise SequenceError('sample token exceeds length bounds')
    if any(ord(c) < 32 or ord(c) == 127 or c in ':<>|?*"#=' for c in raw):
        raise SequenceError('unsupported sample token character')
    normalized = raw.replace('\\', '/')
    if normalized.startswith('/') or normalized.endswith('/'):
        raise SequenceError('sample token must be a relative file identifier')
    parts = normalized.split('/')
    if any(not p or p in ('.', '..') or p != p.strip() for p in parts):
        raise SequenceError('sample token contains ambiguous or parent path component')
    return '/'.join(parts)


def _default_prefix(value: str) -> str:
    if type(value) is not str or not value or not value.endswith(('/', '\\')):
        raise SequenceError('SFZ default_path must be a relative directory ending with slash')
    return sample_token(value[:-1]) + '/'


@dataclass(frozen=True, slots=True)
class SFZToken:
    kind: str
    key: str
    value: str
    line: int


class _Scanner:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.line = 1

    def _advance(self, stop: int):
        self.line += self.text.count('\n', self.pos, stop)
        self.pos = stop

    def _skip(self):
        while self.pos < len(self.text):
            if self.text[self.pos].isspace():
                self._advance(self.pos + 1)
            elif self.text.startswith('//', self.pos):
                end = self.text.find('\n', self.pos)
                self._advance(len(self.text) if end == -1 else end)
            elif self.text.startswith('/*', self.pos):
                end = self.text.find('*/', self.pos + 2)
                if end == -1:
                    raise AudioFormatError('unterminated SFZ block comment')
                self._advance(end + 2)
            else:
                break

    def _value(self):
        while self.pos < len(self.text) and self.text[self.pos] in ' \t':
            self._advance(self.pos + 1)
        start = self.pos
        if start < len(self.text) and self.text[start] == '"':
            stop = self.text.find('"', start + 1)
            if stop == -1 or '\n' in self.text[start:stop] or '\r' in self.text[start:stop]:
                raise AudioFormatError('unterminated or multiline SFZ quoted value')
            value = self.text[start + 1:stop]
            self._advance(stop + 1)
            if self.pos < len(self.text) and not (self.text[self.pos].isspace()
                    or self.text[self.pos] == '<' or self.text.startswith(('//', '/*'), self.pos)):
                raise AudioFormatError('invalid delimiter after SFZ quoted value')
        else:
            stop = start
            while stop < len(self.text):
                char = self.text[stop]
                if char in '\r\n<' or self.text.startswith(('//', '/*'), stop):
                    break
                if char in ' \t':
                    look = stop + 1
                    while look < len(self.text) and self.text[look] in ' \t':
                        look += 1
                    if _OPCODE.match(self.text, look) or self.text.startswith('#', look):
                        break
                    # Skip the whitespace run once, avoiding quadratic scans.
                    stop = look
                    continue
                stop += 1
                if stop - start > MAX_SFZ_VALUE + 32:
                    raise AudioLimitError('SFZ opcode value exceeds byte budget')
            value = self.text[start:stop].strip()
            self._advance(stop)
        if not value or len(value) > MAX_SFZ_VALUE:
            raise AudioFormatError('empty or oversized SFZ opcode value')
        if any(ord(c) < 32 and c != '\t' for c in value) or '\x7f' in value or value.startswith('#') or '$' in value:
            raise AudioFormatError('SFZ macros, directives and control characters are unsupported')
        return value

    def token(self):
        self._skip()
        if self.pos == len(self.text):
            return None
        line = self.line
        if self.text[self.pos] == '#':
            raise AudioFormatError('SFZ includes and preprocessor directives are unsupported')
        match = _HEADER.match(self.text, self.pos)
        if match:
            self._advance(match.end())
            key = match[1].lower()
            if key not in _HEADERS:
                raise AudioFormatError(f'unsupported SFZ header on line {line}: {key}')
            return SFZToken('header', key, '', line)
        match = _OPCODE.match(self.text, self.pos)
        if match is None:
            raise AudioFormatError(f'invalid SFZ token on line {line}')
        self._advance(match.end())
        return SFZToken('opcode', match[1].lower(), self._value(), line)


def tokenize_sfz(data: bytes) -> tuple[SFZToken, ...]:
    if type(data) is not bytes or not 1 <= len(data) <= MAX_SFZ_BYTES:
        raise AudioLimitError('SFZ source exceeds byte bounds or is empty')
    try:
        text = data.decode('utf-8-sig', errors='strict')
    except UnicodeDecodeError as exc:
        raise AudioFormatError('SFZ source must be UTF-8') from exc
    if any(ord(c) < 32 and c not in '\t\r\n' or ord(c) == 127 for c in text):
        raise AudioFormatError('SFZ source contains unsupported control characters')
    scanner = _Scanner(text)
    tokens = []
    while (token := scanner.token()) is not None:
        tokens.append(token)
        if len(tokens) > MAX_SFZ_TOKENS:
            raise AudioLimitError('SFZ source exceeds token budget')
    return tuple(tokens)


@dataclass(frozen=True, slots=True)
class SFZRegion:
    index: int
    group: int
    line: int
    sample: str
    opcodes: tuple[tuple[str, str], ...]

    @property
    def values(self) -> Mapping[str, str]:
        return MappingProxyType(dict(self.opcodes))

    def summary(self) -> dict:
        return {'index': self.index, 'group': self.group, 'line': self.line,
                'sample_token': self.sample, 'opcodes': dict(self.opcodes)}


@dataclass(frozen=True, slots=True)
class SFZDocument:
    source_sha256: str
    source_bytes: int
    control_opcodes: tuple[tuple[str, str], ...]
    regions: tuple[SFZRegion, ...]

    @property
    def samples(self) -> tuple[str, ...]:
        return tuple(sorted({r.sample for r in self.regions}))

    def summary(self, *, include_regions: bool = False) -> dict:
        if type(include_regions) is not bool:
            raise SequenceError('include_regions must be Boolean')
        result = {'protocol': 'sonumio-sfz-inspection-v1', 'source_sha256': self.source_sha256,
                  'source_bytes': self.source_bytes, 'region_count': len(self.regions),
                  'sample_tokens': self.samples, 'control_opcodes': dict(self.control_opcodes),
                  'effective_opcodes': sorted({k for r in self.regions for k, _ in r.opcodes}),
                  'external_files_opened': False, 'source_rights_verified': False}
        if include_regions:
            result['regions'] = [r.summary() for r in self.regions]
        return result


def parse_sfz(data: bytes) -> SFZDocument:
    tokens = tokenize_sfz(data)
    levels = {name: {} for name in _HEADERS}
    current = None
    group = 0
    region_line = 0
    regions = []
    control_seen = False
    region_seen = False
    prefix = ''

    def finish_region():
        if current != 'region':
            return
        effective = {**levels['global'], **levels['master'], **levels['group'], **levels['region']}
        if len(effective) > MAX_SFZ_OPCODES:
            raise AudioLimitError('SFZ effective region exceeds opcode budget')
        if 'sample' not in effective:
            raise AudioFormatError(f'SFZ region at line {region_line} has no sample')
        # A default path must never turn an absolute sample into a relative
        # token. Validate the sample before adding the normalized prefix.
        token = sample_token(effective.pop('sample'))
        token = sample_token(token, prefix=prefix)
        regions.append(SFZRegion(len(regions), group, region_line, token, tuple(sorted(effective.items()))))
        if len(regions) > MAX_SFZ_REGIONS:
            raise AudioLimitError('SFZ exceeds region budget')

    for token in tokens:
        if token.kind == 'header':
            finish_region()
            name = token.key
            if current == 'control':
                prefix = _default_prefix(levels['control']['default_path']) if 'default_path' in levels['control'] else ''
            if name == 'control':
                if current is not None or control_seen:
                    raise AudioFormatError('SFZ control header is supported only at the start')
                control_seen = True
            if name == 'global':
                levels['master'] = {}; levels['group'] = {}; group += 1
            elif name == 'master':
                levels['group'] = {}; group += 1
            elif name == 'group':
                group += 1
            elif name == 'region':
                region_line = token.line; region_seen = True
            levels[name] = {}
            current = name
        else:
            if current is None:
                raise AudioFormatError(f'SFZ opcode before a header on line {token.line}')
            row = levels[current]
            if token.key in row:
                raise AudioFormatError(f'duplicate SFZ opcode in one scope: {token.key}')
            row[token.key] = token.value
            if len(row) > MAX_SFZ_OPCODES:
                raise AudioLimitError('SFZ scope exceeds opcode budget')
    finish_region()
    if not region_seen:
        raise AudioFormatError('SFZ must contain at least one playable region')
    return SFZDocument(sha256(data).hexdigest(), len(data), tuple(sorted(levels['control'].items())), tuple(regions))


_NOTE = re.compile(r'([A-Ga-g])([#b]?)(-?[0-9]{1,2})\Z')
_INT = re.compile(r'[+-]?[0-9]{1,10}\Z')
_NUMBER = re.compile(r'[+-]?(?:[0-9]{1,10}(?:\.[0-9]{0,9})?|\.[0-9]{1,9})\Z')


def sfz_integer(value: str, label: str, low: int, high: int) -> int:
    if type(value) is not str or not _INT.fullmatch(value):
        raise SequenceError(f'invalid SFZ integer: {label}')
    return _integer(int(value), label, low, high)


def sfz_number(value: str, label: str, low: float, high: float) -> float:
    if type(value) is not str or not _NUMBER.fullmatch(value):
        raise SequenceError(f'invalid SFZ number: {label}')
    result = float(value)
    if not low <= result <= high:
        raise SequenceError(f'SFZ {label} outside supported range')
    return result


def sfz_key(value: str) -> int:
    if type(value) is not str:
        raise SequenceError('invalid SFZ key')
    if _INT.fullmatch(value):
        return sfz_integer(value, 'MIDI key', 0, 127)
    match = _NOTE.fullmatch(value)
    if not match:
        raise SequenceError('unsupported SFZ note name (use MIDI number or C4 notation)')
    note, accidental, octave = match.groups()
    semitone = {'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[note.upper()]
    semitone += {'':0,'#':1,'b':-1}[accidental]
    return _integer((int(octave)+1)*12+semitone, 'MIDI key', 0, 127)
