"""Shared strict local archive transport, independent of render engines."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import struct
import tempfile
import zipfile

from .errors import AudioFormatError, AudioIntegrityError, AudioLimitError
from .sample_sequence import SequenceError

def _asset_path(index: int) -> str:
    # Never interpolate an authored identifier into an archive path.
    return f"pcm/{index:03d}.f32le"

def _member(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o600) << 16
    return info

def _validate_container(data: bytes, archive: zipfile.ZipFile) -> None:
    """Require contiguous ordinary ZIP members and a terminal central directory.

    Reject concatenated archives, hidden preambles, appended bytes, local
    metadata disagreement and unreferenced gaps. The format intentionally
    does not support ZIP64, split disks or streaming data descriptors.
    """
    if len(data) < 22:
        raise AudioFormatError("truncated portable archive")
    sig, disk, central_disk, disk_count, count, size, offset, comment = struct.unpack_from(
        "<4s4H2IH", data, len(data) - 22)
    if (sig != b"PK\x05\x06" or disk or central_disk or comment
            or disk_count != count or count != len(archive.infolist())
            or offset + size != len(data) - 22):
        raise AudioFormatError("invalid terminal portable archive directory")
    position = 0
    for entry in sorted(archive.infolist(), key=lambda item: item.header_offset):
        if entry.header_offset != position or position + 30 > offset:
            raise AudioFormatError("portable archive has overlapping or hidden local data")
        fields = struct.unpack_from("<4s5H3I2H", data, position)
        sig, version, flags, method, _, _, crc, compressed, plain, name_len, extra_len = fields
        start = position + 30
        end = start + name_len
        if (sig != b"PK\x03\x04" or version != 20 or flags or method or extra_len
                or crc != entry.CRC or compressed != entry.compress_size
                or plain != entry.file_size or end + compressed > offset
                or data[start:end] != entry.filename.encode("ascii", errors="replace")):
            raise AudioFormatError("portable archive local metadata mismatch")
        position = end + compressed
    if position != offset:
        raise AudioFormatError("portable archive contains hidden local data")
    # ZIP's central directory parser may tolerate trailing uninterpreted
    # bytes in the directory. Every record must use the canonical metadata
    # lengths and consume the exact declared directory range.
    position = offset
    for entry in archive.infolist():
        if position + 46 > len(data) - 22:
            raise AudioFormatError("truncated portable central directory")
        sig = data[position:position + 4]
        name_len, extra_len, comment_len = struct.unpack_from("<3H", data, position + 28)
        end = position + 46 + name_len
        if (sig != b"PK\x01\x02" or extra_len or comment_len
                or end > len(data) - 22
                or data[position + 46:end] != entry.filename.encode("ascii", errors="replace")):
            raise AudioFormatError("invalid portable central directory entry")
        position = end
    if position != len(data) - 22:
        raise AudioFormatError("portable archive contains hidden central directory data")

def _checked_zip_members(archive: zipfile.ZipFile, *, kind: str, index_name: str,
                         min_members: int, max_members: int, max_index_bytes: int,
                         max_payload_bytes: int, max_member_bytes: int | None = None) -> dict[str, zipfile.ZipInfo]:
    """Shared strict metadata gate for all local sequencer ZIP transports.

    The format-specific caller subsequently checks exact membership against
    its verified manifest and validates the contiguous ZIP byte structure.
    """
    entries = archive.infolist()
    if not min_members <= len(entries) <= max_members:
        raise AudioFormatError(f"invalid {kind} member count")
    if archive.comment:
        raise AudioFormatError(f"{kind} cannot contain comments")
    result = {}
    total = 0
    for entry in entries:
        if (entry.filename != entry.orig_filename or entry.filename in result
                or entry.is_dir() or entry.extra or entry.comment
                or entry.compress_type != zipfile.ZIP_STORED
                or entry.flag_bits != 0 or entry.file_size != entry.compress_size
                or entry.file_size <= 0):
            raise AudioFormatError(f"invalid {kind} member metadata")
        if entry.create_system != 3 or stat.S_IFMT(entry.external_attr >> 16) != stat.S_IFREG:
            raise AudioFormatError(f"{kind} members must be regular files")
        if max_member_bytes is not None and entry.file_size > max_member_bytes:
            raise AudioLimitError(f"{kind} member exceeds individual byte budget")
        total += entry.file_size
        if total > max_payload_bytes:
            raise AudioLimitError(f"{kind} member bytes exceed budget")
        result[entry.filename] = entry
    if index_name not in result or result[index_name].file_size > max_index_bytes:
        raise AudioFormatError(f"missing or oversized {kind} manifest")
    return result

def _read_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, size: int) -> bytes:
    if info.file_size != size:
        raise AudioIntegrityError("portable archive member length mismatch")
    with archive.open(info, "r") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise AudioIntegrityError("truncated portable archive member")
    return data

def _read_local_bytes(path: str | Path, maximum_bytes: int) -> bytes:
    """Bound a regular file snapshot and reject obvious in-flight changes."""
    file = Path(path)
    if not file.is_file() or file.is_symlink():
        raise AudioFormatError("input must be a regular non-symlink file")
    flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) |
             getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    descriptor = os.open(file, flags)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise AudioFormatError("input must be a regular file")
        if before.st_size > maximum_bytes:
            raise AudioLimitError("input exceeds byte budget")
        data = stream.read(maximum_bytes + 1)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns) or len(data) != before.st_size:
            raise AudioIntegrityError("input changed during snapshot read")
    return data

def _atomic_publish(destination: Path, data: bytes, *, suffix: str, overwrite: bool) -> None:
    """Publish the exact checked bytes at a trusted local destination."""
    if type(overwrite) is not bool:
        raise SequenceError("overwrite must be boolean")
    if destination.suffix.lower() != suffix or destination.is_symlink():
        raise AudioFormatError(f"destination must be a non-symlink {suffix} path")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent,
                                         prefix=".sonumio-project-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            if destination.is_symlink():
                raise AudioFormatError("destination became a symlink")
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
