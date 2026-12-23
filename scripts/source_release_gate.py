"""Audit and smoke-test a pinned Sonumio source candidate without publishing it.

Run: python scripts/source_release_gate.py --smoke
Uses tracked Git source only, then a disposable virtual environment.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unicodedata
import venv
import wave
import zipfile

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = frozenset({
    "pyproject.toml", "README.md", "LICENSE",
    "src/sonumio/__init__.py", "src/sonumio/cli.py",
    "src/sonumio/api.py", "src/sonumio/engines/procedural.py",
    "web/package.json", "scripts/source_release_gate.py",
    "src/sonumio/demo.py", "src/sonumio/audio_core/stream_spectrum.py",
    "src/sonumio/audio_core/spectrum_cli.py",
    "src/sonumio/audio_core/granular.py", "src/sonumio/audio_core/modal_synthesis.py",
    "src/sonumio/audio_core/spatial_motion.py", "src/sonumio/audio_core/mastering.py",
    "src/sonumio/audio_core/asset_pack.py", "src/sonumio/audio_core/asset_archive.py",
    "src/sonumio/audio_core/asset_selection.py",
})
BANNED_PARTS = frozenset({
    ".git", "node_modules", "dist", "build", "outputs", "checkpoints",
    "recordings", "private-data", ".venv", "__pycache__", ".pytest_cache",
})
BANNED_SUFFIXES = frozenset({
    ".wav", ".flac", ".mp3", ".ogg", ".mp4", ".npz", ".npy", ".pt",
    ".pth", ".ckpt", ".safetensors", ".onnx", ".pkl", ".pickle",
    ".h5", ".hdf5", ".exe", ".dll", ".dylib", ".so",
    ".pem", ".key", ".p12", ".pfx", ".sqlite", ".db",
    ".scorpus", ".stcheckpoint", ".partial",
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar",
    ".aiff", ".aif", ".m4a", ".aac", ".webm", ".mkv", ".opus",
    ".whl", ".msi", ".dmg", ".iso", ".obj", ".o", ".lib", ".a",
})
# Check known binary signatures independently of extensions. These are
# narrow format guards, not general secret scanning or authenticity checks.
PRIVATE_ARTIFACT_MAGIC = (
    b"SCORPUS1", b"STCP0001", b"SLHAND01", b"SLCROP01",
    b"\x93NUMPY", b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08",
    b"\x1f\x8b\x08", b"BZh", b"\xfd7zXZ\x00", b"7z\xbc\xaf\x27\x1c",
    b"Rar!\x1a\x07", b"\x7fELF", b"\x89HDF\r\n\x1a\n",
    b"SQLite format 3\x00", b"\x1a\x45\xdf\xa3",
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
)

def reject_artifact_contents(path: str, data: bytes) -> None:
    if data.startswith(PRIVATE_ARTIFACT_MAGIC):
        raise RuntimeError(f"Binary artifact signature in source entry: {path}")
    if (len(data) >= 12 and data[:4] in (b"RIFF", b"RF64", b"RIFX")
            and data[8:12] == b"WAVE"):
        raise RuntimeError(f"Binary artifact signature in source entry: {path}")
    if data.startswith((b"fLaC", b"OggS")):
        raise RuntimeError(f"Binary artifact signature in source entry: {path}")
    # Container formats with identifiers at fixed nonzero offsets.
    if ((len(data) >= 12 and data[:4] == b"FORM" and data[8:12] in (b"AIFF", b"AIFC"))
            or (len(data) >= 12 and data[4:8] == b"ftyp")
            or (len(data) >= 263 and data[257:262] == b"ustar")):
        raise RuntimeError(f"Binary artifact signature in source entry: {path}")
    # A DOS header alone can also occur in legitimate text. Require the
    # bounded PE pointer and its signature before classifying it as PE.
    if len(data) >= 64 and data[:2] == b"MZ":
        offset = int.from_bytes(data[60:64], "little")
        if 64 <= offset <= len(data) - 4 and data[offset:offset + 4] == b"PE\x00\x00":
            raise RuntimeError(f"Binary artifact signature in source entry: {path}")


WINDOWS_DEVICES = frozenset({
    "con", "prn", "aux", "nul", "conin$", "conout$",
    *(f"{kind}{digit}" for kind in ("com", "lpt") for digit in "123456789¹²³"),
})
WINDOWS_FORBIDDEN = frozenset('<>:"|?*\\')


def _portable_path_part(part: str) -> bool:
    """Check one archive component before any extraction on any platform."""
    if (not part or part.endswith((" ", "."))
            or any(ch in WINDOWS_FORBIDDEN or unicodedata.category(ch) == "Cc" for ch in part)
            or unicodedata.normalize("NFC", part) != part):
        return False
    # Windows treats devices as reserved even with a suffix; spaces before
    # the first dot do not make a reserved device name safe.
    stem = part.split(".", 1)[0].rstrip(" ").casefold()
    return stem not in WINDOWS_DEVICES

MAX_FILES = 2000
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024


def _run(args: list[str], *, cwd: Path,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, env=env, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def _validate_version(version: str) -> str:
    if (type(version) is not str
            or not re.fullmatch(r"(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})", version)):
        raise RuntimeError("Expected canonical numeric source version (major.minor.patch)")
    return version


@dataclass(frozen=True)
class SourceCandidate:
    commit: str
    version: str

    def __post_init__(self):
        if type(self.commit) is not str or not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", self.commit):
            raise RuntimeError("Expected full pinned Git commit hash")
        _validate_version(self.version)

    @property
    def tag(self) -> str:
        return f"v{self.version}"

    @property
    def prefix(self) -> str:
        return f"sonumio-{self.tag}/"


def resolve_candidate(expected_version: str | None = None) -> SourceCandidate:
    if expected_version is not None:
        _validate_version(expected_version)
    commit = _run(["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=ROOT).stdout.strip()
    source = _run(["git", "show", f"{commit}:pyproject.toml"], cwd=ROOT).stdout
    project = tomllib.loads(source)["project"]
    version = _validate_version(project.get("version"))
    if expected_version is not None and version != expected_version:
        raise RuntimeError(f"Expected source version {expected_version}, found {version}")
    return SourceCandidate(commit, version)


def _make_archive(archive: Path, candidate: SourceCandidate, *, format: str = 'tar.gz') -> None:
    if format not in ('tar.gz', 'zip'):
        raise ValueError('Unsupported source archive format')
    # On Windows, core.autocrlf=true can change bytes INSIDE git archive.
    # GitHub source snapshots must preserve committed blobs exactly.
    _run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf",
          "archive", f"--format={format}", f"--prefix={candidate.prefix}",
          f"--output={archive}", candidate.commit], cwd=ROOT)
    if not archive.is_file() or archive.stat().st_size == 0:
        raise RuntimeError("Git source archive was not created")


MAX_ARCHIVE_BYTES = 40 * 1024 * 1024
MAX_ENTRIES = 4000


class SourceEntries:
    """Shared bounded archive path and content accumulator (never extracts)."""

    def __init__(self, candidate):
        self.prefix = candidate.prefix
        self.seen_paths = set()
        self.files = {}
        self.directories = set()
        self.total_size = 0
        self.entries = 0
        self.root_seen = False

    def accept(self, name, *, directory, regular, size, read):
        self.entries += 1
        if self.entries > MAX_ENTRIES:
            raise RuntimeError("Source archive exceeds entry review limits")
        if name in (self.prefix, self.prefix.rstrip("/")):
            if not directory or self.root_seen or size != 0:
                raise RuntimeError("Invalid or duplicate archive root")
            self.root_seen = True
            return
        if not name.startswith(self.prefix):
            raise RuntimeError("Unexpected source archive prefix")
        relative = name[len(self.prefix):]
        path = PurePosixPath(relative)
        if (path.is_absolute() or ".." in path.parts or "\\" in relative
                or not path.parts or any(ord(ch) < 32 or ord(ch) == 127 for ch in relative)
                or any(not _portable_path_part(part) for part in path.parts)):
            raise RuntimeError(f"Unsafe archive path: {relative}")
        canonical = path.as_posix()
        if relative != canonical and not (directory and relative == canonical + "/"):
            raise RuntimeError(f"Noncanonical source path: {relative}")
        folded = canonical.casefold()
        if folded in self.seen_paths:
            raise RuntimeError(f"Duplicate or case-colliding source path: {relative}")
        self.seen_paths.add(folded)
        if any(part.casefold() in BANNED_PARTS for part in path.parts):
            raise RuntimeError(f"Private or generated directory: {relative}")
        if directory:
            if size != 0:
                raise RuntimeError(f"Unexpected directory payload: {relative}")
            self.directories.add(canonical)
            return
        if not regular:
            raise RuntimeError(f"Non-regular archive entry: {relative}")
        if (path.suffix.lower() in BANNED_SUFFIXES
                or path.name.lower() in {".env", ".npmrc", "id_rsa", "id_ed25519"}):
            raise RuntimeError(f"Binary or sensitive artifact: {relative}")
        if not 0 <= size <= MAX_FILE_BYTES:
            raise RuntimeError(f"Unexpectedly large or invalid source entry: {relative}")
        self.total_size += size
        if self.total_size > MAX_TOTAL_BYTES or len(self.files) >= MAX_FILES:
            raise RuntimeError("Source archive exceeds review limits")
        data = read()
        if len(data) != size:
            raise RuntimeError(f"Source archive entry changed: {relative}")
        reject_artifact_contents(relative, data)
        self.files[canonical] = data


def _read_archive(archive: Path, candidate: SourceCandidate, format: str) -> SourceEntries:
    if not 0 < archive.stat().st_size <= MAX_ARCHIVE_BYTES:
        raise RuntimeError("Compressed source archive exceeds review limits")
    entries = SourceEntries(candidate)
    if format == "tar.gz":
        with tarfile.open(archive, mode="r:gz") as tar:
            for member in tar:
                def read():
                    stream = tar.extractfile(member)
                    if stream is None:
                        raise RuntimeError(f"Unreadable source entry: {member.name}")
                    with stream:
                        return stream.read(MAX_FILE_BYTES + 1)
                entries.accept(member.name, directory=member.isdir(), regular=member.isfile(),
                               size=member.size, read=read)
    elif format == "zip":
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                mode = stat.S_IFMT(member.external_attr >> 16)
                directory = member.is_dir()
                regular = mode in (0, stat.S_IFREG)
                if (member.flag_bits & 1 or member.compress_type not in
                        (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or (directory and mode not in (0, stat.S_IFDIR))
                        or (not directory and not regular)):
                    raise RuntimeError(f"Unsupported or non-regular ZIP entry: {member.filename}")
                # zipfile truncates names at NUL; compare with original filename.
                if member.orig_filename != member.filename:
                    raise RuntimeError("Noncanonical ZIP entry name")
                def read():
                    with zipped.open(member) as stream:
                        return stream.read(MAX_FILE_BYTES + 1)
                entries.accept(member.filename, directory=directory, regular=regular,
                               size=member.file_size, read=read)
    else:
        raise ValueError("Unsupported source archive format")
    return entries


def _audit_archive(archive: Path, candidate: SourceCandidate, *, format: str = "tar.gz") -> dict[str, object]:
    entries = _read_archive(archive, candidate, format)
    files, total_size = entries.files, entries.total_size
    # Check *content* against each canonical Git blob object, not just its
    # length. Same-size archive tampering must never pass this release gate.
    # Support Git repositories using either SHA-1 or SHA-256 object formats.
    object_format = _run(
        ["git", "rev-parse", "--show-object-format"], cwd=ROOT
    ).stdout.strip()
    if object_format not in ("sha1", "sha256"):
        raise RuntimeError("Unsupported Git object format for release audit")
    tracked: dict[str, tuple[int, str]] = {}
    tree_output = _run(["git", "ls-tree", "-r", "-l", "-z", candidate.commit], cwd=ROOT).stdout
    for line in tree_output.split("\0"):
        if not line:
            continue
        header, separator, filename = line.partition("\t")
        pieces = header.split()
        if separator != "\t" or len(pieces) != 4 or pieces[1] != "blob" or pieces[0] not in ("100644", "100755"):
            raise RuntimeError("Unexpected Git tree entry in source audit")
        if filename in tracked:
            raise RuntimeError(f"Duplicate Git tree entry: {filename}")
        tracked[filename] = (int(pieces[3]), pieces[2])
    if files.keys() != tracked.keys():
        raise RuntimeError("Source archive paths differ from the committed tree")
    # Git has no independent empty directory objects. Every exported
    # directory must be an ancestor of an actual tracked source file.
    expected_directories = {
        parent.as_posix() for filename in tracked
        for parent in PurePosixPath(filename).parents if parent != PurePosixPath(".")
    }
    if not entries.root_seen or entries.directories != expected_directories:
        raise RuntimeError("Source archive directories differ from the committed tree")
    for filename, data in files.items():
        expected_size, expected_oid = tracked[filename]
        if len(data) != expected_size:
            raise RuntimeError(f"Noncanonical exported source bytes: {filename}")
        blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
        digest = (hashlib.sha1(blob).hexdigest() if object_format == "sha1"
                  else hashlib.sha256(blob).hexdigest())
        if digest != expected_oid:
            raise RuntimeError(f"Source archive Git blob checksum mismatch: {filename}")
    missing = sorted(REQUIRED.difference(files))
    if missing:
        raise RuntimeError(f"Missing buildable-source entries: {missing}")
    project = tomllib.loads(files["pyproject.toml"].decode("utf-8"))["project"]
    if project.get("name") != "sonumio" or project.get("version") != candidate.version:
        raise RuntimeError("Python package metadata differs from pinned source candidate")
    if project.get("license") != "Apache-2.0":
        raise RuntimeError("Sonumio source-license metadata changed")
    package_init = files["src/sonumio/__init__.py"].decode("utf-8")
    declarations = [
        node.value for node in ast.parse(package_init).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
    ]
    if (len(declarations) != 1 or not isinstance(declarations[0], ast.Constant)
            or declarations[0].value != candidate.version):
        raise RuntimeError("Python module version differs from pyproject.toml")
    api_source = files["src/sonumio/api.py"].decode("utf-8")
    if "version=__version__" not in api_source:
        raise RuntimeError("API version must follow the package version")
    web = json.loads(files["web/package.json"])
    if web.get("private") is not True:
        raise RuntimeError("Web package must remain private / unpublished")
    if web.get("version") != candidate.version:
        raise RuntimeError("Web package version differs from source candidate")
    if not any(key.startswith("tests/test_") and key.endswith(".py")
               for key in files):
        raise RuntimeError("Source archive has no tests")
    return {
        "tag_candidate": candidate.tag, "commit_candidate": candidate.commit,
        "software_version": candidate.version, "archive_format": format, "source_files": len(files),
        "source_bytes": total_size,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "canonical_blob_bytes_verified": True,
        "canonical_directory_tree_verified": True,
        "canonical_blob_hashes_verified": True,
        "published": False, "binary_or_model_artifacts": 0,
    }


def _smoke_archive(archive: Path, work: Path, candidate: SourceCandidate) -> dict[str, object]:
    version = candidate.version
    work.mkdir(parents=True, exist_ok=False)
    venv_dir = work / "isolated-env"
    venv.EnvBuilder(with_pip=True, clear=True).create(venv_dir)
    if os.name == "nt":
        python = venv_dir / "Scripts" / "python.exe"
        console = venv_dir / "Scripts" / "sonumio.exe"
        bank_console = venv_dir / "Scripts" / "sonumio-sample-bank.exe"
        midi_console = venv_dir / "Scripts" / "sonumio-instrument.exe"
    else:
        python = venv_dir / "bin" / "python"
        console = venv_dir / "bin" / "sonumio"
        bank_console = venv_dir / "bin" / "sonumio-sample-bank"
        midi_console = venv_dir / "bin" / "sonumio-instrument"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    _run([str(python), "-m", "pip", "install", "--no-input",
          "--disable-pip-version-check", str(archive)], cwd=work, env=env)
    version_check = (
        "from importlib.metadata import version; "
        "import sonumio; from sonumio.api import app; "
        f"assert version('sonumio') == '{version}'; "
        f"assert sonumio.__version__ == '{version}'; "
        f"assert app.version == '{version}'"
    )
    _run([str(python), "-c", version_check], cwd=work, env=env)
    reported = _run([str(console), "--version"], cwd=work, env=env).stdout.strip()
    if reported != f"sonumio {version}":
        raise RuntimeError(f"Unexpected console-script version: {reported}")
    registered = _run([str(console), "models"], cwd=work, env=env).stdout
    if "procedural-sfx-v0" not in registered:
        raise RuntimeError("Installed source lacks procedural engine registration")
    destination = work / "source-built-smoke.wav"
    _run([str(console), "generate", "rain", "--seconds", "0.5",
          "--seed", "7", "--output", str(destination)], cwd=work, env=env)
    with wave.open(str(destination), "rb") as source:
        if (source.getframerate() != 24_000 or source.getnchannels() != 1
                or source.getsampwidth() != 2 or source.getnframes() != 12_000):
            raise RuntimeError("Installed source produced invalid PCM WAV")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    inspected = json.loads(_run([
        str(console), "wav-inspect", str(destination),
        "--expected-sha256", digest, "--timeline", "--continuity",
        "--quiet-intervals", "--channel-relationships",
    ], cwd=work, env=env).stdout)
    if (inspected.get("source_sha256") != digest
            or inspected.get("source_verified") is not True
            or inspected.get("frames") != 12000
            or inspected.get("signal_health", {}).get("clipping_fraction") != 0
            or not {"timeline", "frame_continuity", "quiet_intervals",
                    "channel_relationships"}.issubset(inspected)):
        raise RuntimeError("Installed source WAV inspection failed")
    spectrum = json.loads(_run([
        str(python), "-m", "sonumio.audio_core.spectrum_cli", str(destination),
        "--expected-sha256", digest, "--fft-frames", "256", "--include-bins",
    ], cwd=work, env=env).stdout)
    _check_spectrum_smoke(spectrum, digest, destination)
    demo_path = work / "source-built-demo.wav"
    demo = json.loads(_run([
        str(python), "-m", "sonumio.demo", "--output", str(demo_path),
    ], cwd=work, env=env).stdout)
    _check_demo_smoke(demo, demo_path, version)
    repeated = work / "source-built-demo-repeat.wav"
    repeat = json.loads(_run([
        str(python), "-m", "sonumio.demo", "--output", str(repeated),
        "--expected-sha256", demo["wav_sha256"],
    ], cwd=work, env=env).stdout)
    if (repeat != demo or repeated.read_bytes() != demo_path.read_bytes()):
        raise RuntimeError("Installed source procedural demo is not reproducible")
    sound_design = _smoke_sound_design(console, work, env, destination, digest)
    bank_help = _run([str(bank_console), "--help"], cwd=work, env=env).stdout
    if "mix-batch" not in bank_help or "prepare" not in bank_help:
        raise RuntimeError("Installed sample-bank console entrypoint is incomplete")
    sample_bank = _smoke_sample_bank(console, work, env)
    midi = _smoke_polyphonic_midi(midi_console, work, env)
    return {
        **sound_design, **sample_bank, **midi,
        "installed_version": reported, "source_install": "isolated non-editable",
        "generated_wav_frames": 12_000,
        "verified_wav_inspection": True, "verified_spectrum": True,
        "verified_demo": True, "demo_repeat_identical": True,
        "demo_wav_sha256": demo["wav_sha256"], "uploaded_artifacts": 0,
    }


def _polyphonic_smoke_score(*, with_sustain=False):
    # Two voices in different tracks. At 96 PPQ, the first quarter at 120 BPM
    # lasts 24,000 samples and the second at 240 BPM lasts 12,000 (48 kHz).
    # Both gates close at sample 36,000, followed by the 4,800-frame sine tail.
    conductor = bytes.fromhex("00ff510307a120 60ff510303d090 60ff2f00")
    lower = bytes.fromhex("00903c64 8140803c00 00ff2f00")
    upper = bytes.fromhex("6091436e 60814300 00ff2f00")
    if with_sustain:
        lower = bytes.fromhex("00b0407f") + lower
    tracks = (conductor, lower, upper)
    return bytes.fromhex("4d54686400000006000100030060") + b"".join(
        b"MTrk" + len(track).to_bytes(4, "big") + track for track in tracks
    )


def _polyphonic_sustain_score(*, unsupported_control=False):
    # 500 PPQ at 120 BPM: each tick is 48 samples at 48 kHz. The
    # first and retriggered notes defer to tick 32 on channel 0, but
    # channel 1 releases at tick 13. The final running-status value
    # lifts the pedal. The 0.7 s bell release gives 35,136 total frames.
    track = bytes.fromhex(
        "00903c70 02913e61 06b04040 04903c00 01813e00 "
        "02903c45 05803c00 01b0407f 0b403f")
    if unsupported_control:
        track += bytes.fromhex("01b0017f")  # CC1 after successful CC64
    track += bytes.fromhex("00ff2f00")
    return (bytes.fromhex("4d546864000000060000000101f4")
            + b"MTrk" + len(track).to_bytes(4, "big") + track)


def _check_polyphonic_midi(report, destination, midi_digest):
    expected = {
        "protocol": "sonumio-polyphonic-render-v1",
        "midi_sha256": midi_digest, "midi_format": 1, "midi_tracks": 3,
        "midi_ppq": 96, "midi_tempo_changes": 2, "instrument": "sine",
        "sample_rate": 48000, "channels": 2, "bits": 24, "frames": 40800,
        "started": 2, "peak_active": 2, "stolen": 0, "dropped": 0, "clipping": 0,
    }
    if (report.get("model_inference") is not False
            or any(report.get(key) != item for key, item in expected.items())):
        raise RuntimeError("Installed polyphonic MIDI receipt or timing mismatch")
    return _check_generated_pcm({"output_sha256": report.get("sha256")},
                                destination, (48000, 2, 3, 40800))


def _check_polyphonic_sustain(report, destination, midi_digest):
    expected = {
        "protocol": "sonumio-polyphonic-render-v1",
        "midi_sha256": midi_digest, "midi_format": 0, "midi_tracks": 1,
        "midi_ppq": 500, "midi_tempo_changes": 1, "instrument": "bell",
        "sample_rate": 48000, "channels": 2, "bits": 24, "frames": 35136,
        "started": 3, "peak_active": 3, "stolen": 0, "dropped": 0, "clipping": 0,
    }
    if (report.get("model_inference") is not False
            or any(report.get(key) != item for key, item in expected.items())):
        raise RuntimeError("Installed polyphonic sustain receipt or timing mismatch")
    return _check_generated_pcm({"output_sha256": report.get("sha256")},
                                destination, (48000, 2, 3, 35136))


def _smoke_polyphonic_midi(console, work, env):
    source = work / "polyphonic MIDI score.mid"
    destination = work / "polyphonic MIDI render.wav"
    repeat = work / "polyphonic MIDI repeat.wav"
    source.write_bytes(_polyphonic_smoke_score())
    midi_digest = hashlib.sha256(source.read_bytes()).hexdigest()

    command = [str(console), "synthesize-midi", str(source), "--instrument", "sine",
               "--sample-rate", "48000", "--channels", "2", "--polyphony", "2"]
    report = json.loads(_run(command + ["--output", str(destination),
                                       "--block-frames", "509"], cwd=work, env=env).stdout)
    digest = _check_polyphonic_midi(report, destination, midi_digest)
    replay = json.loads(_run(command + ["--output", str(repeat),
                                       "--block-frames", "4096",
                                       "--expected-output-sha256", digest],
                             cwd=work, env=env).stdout)
    if (_check_polyphonic_midi(replay, repeat, midi_digest) != digest
            or repeat.read_bytes() != destination.read_bytes()):
        raise RuntimeError("Installed polyphonic MIDI output changed with block partition")

    sustain_source = work / "polyphonic pedal score.mid"
    sustain_wav = work / "polyphonic pedal render.wav"
    sustain_replay = work / "polyphonic pedal repeat.wav"
    sustain_data = _polyphonic_sustain_score()
    sustain_source.write_bytes(sustain_data)
    source_digest = hashlib.sha256(sustain_data).hexdigest()
    command = [str(console), "synthesize-midi", str(sustain_source), "--instrument", "bell",
               "--sample-rate", "48000", "--channels", "2", "--polyphony", "4"]
    held = json.loads(_run(command + ["--output", str(sustain_wav),
                                     "--block-frames", "137"], cwd=work, env=env).stdout)
    sustain_digest = _check_polyphonic_sustain(held, sustain_wav, source_digest)
    held_replay = json.loads(_run(command + ["--output", str(sustain_replay),
                                            "--block-frames", "1021",
                                            "--expected-output-sha256", sustain_digest],
                                  cwd=work, env=env).stdout)
    if (_check_polyphonic_sustain(held_replay, sustain_replay, source_digest) != sustain_digest
            or sustain_replay.read_bytes() != sustain_wav.read_bytes()):
        raise RuntimeError("Installed polyphonic sustain changed with block partition")

    negatives = (
        ("unreleased-pedal", _polyphonic_smoke_score(with_sustain=True), "CC64 needs pedal-up"),
        ("unsupported-cc1", _polyphonic_sustain_score(unsupported_control=True), "MIDI controls"),
        ("truncated", _polyphonic_smoke_score()[:-1], "Invalid MIDI track chunk size"),
    )
    for label, raw, message in negatives:
        invalid = work / f"unsupported-{label}.mid"
        nonexistent = work / f"unsupported-{label}.wav"
        invalid.write_bytes(raw)
        rejected = subprocess.run(
            [str(console), "synthesize-midi", str(invalid), "--instrument", "sine",
             "--output", str(nonexistent)], cwd=work, env=env, check=False, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if (rejected.returncode != 2 or rejected.stdout
                or message not in rejected.stderr or nonexistent.exists()):
            raise RuntimeError(f"Installed MIDI renderer failed to reject {label} before WAV output")
    return {
        "verified_installed_polyphonic_midi": True, "midi_source_sha256": midi_digest,
        "midi_wav_sha256": digest, "midi_wav_frames": 40800,
        "midi_block_partition_identical": True,
        "midi_checked_negative_cases": [label for label, _, _ in negatives],
        "verified_installed_polyphonic_sustain": True,
        "midi_sustain_source_sha256": source_digest, "midi_sustain_wav_sha256": sustain_digest,
        "midi_sustain_wav_frames": 35136, "midi_sustain_block_partition_identical": True,
    }


def _check_generated_pcm(report, destination, geometry):
    """Independently verify the installed CLI's encoded PCM file."""
    data = destination.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if report.get("output_sha256") != digest:
        raise RuntimeError("Installed sound design output digest mismatch")
    with wave.open(str(destination), "rb") as source:
        actual = (source.getframerate(), source.getnchannels(),
                  source.getsampwidth(), source.getnframes())
        if actual != geometry or source.getcomptype() != "NONE":
            raise RuntimeError("Installed sound design PCM geometry mismatch")
        payload = source.readframes(source.getnframes())
    if len(payload) != geometry[1]*geometry[2]*geometry[3] or not any(payload):
        raise RuntimeError("Installed sound design output is empty or silent")
    return digest


def _check_pack_smoke(created, verified, selected, archive, destination):
    """Cross-check the original library report with ZIP and WAV bytes."""
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if (created.get("archive_sha256") != digest
            or verified.get("archive_sha256") != digest
            or selected.get("archive_sha256") != digest
            or verified.get("replayed_assets") != 2
            or verified.get("recipe_replay_verified") is not True
            or verified.get("signature_verified") is not False):
        raise RuntimeError("Installed original sound pack verification mismatch")
    manifest = verified["manifest"]
    if (manifest.get("asset_count") != 2
            or manifest.get("total_frames") != 4800
            or manifest.get("model_inference") is not False
            or manifest.get("recording_sources_used") is not False
            or created.get("manifest") != manifest):
        raise RuntimeError("Installed original sound pack provenance mismatch")
    expected_names = ["manifest.json", "audio/rain-001.wav", "audio/rain-002.wav"]
    with zipfile.ZipFile(archive, "r") as zipped:
        if zipped.namelist() != expected_names:
            raise RuntimeError("Installed sound pack member mismatch")
        embedded = zipped.read("manifest.json")
        if (json.loads(embedded) != manifest
                or hashlib.sha256(embedded).hexdigest() != verified.get("manifest_sha256")):
            raise RuntimeError("Installed sound pack manifest mismatch")
        for record in manifest["assets"]:
            member = zipped.read(record["member"])
            if (hashlib.sha256(member).hexdigest() != record.get("wav_sha256")
                    or len(member) != record.get("bytes")):
                raise RuntimeError("Installed sound pack asset checksum mismatch")
        if destination.read_bytes() != zipped.read(expected_names[-1]):
            raise RuntimeError("Installed selected WAV differs from archive")
    if selected.get("asset") != manifest["assets"][1]:
        raise RuntimeError("Installed selected asset receipt mismatch")
    return _check_generated_pcm(selected, destination, (24000, 1, 2, 2400))


def _smoke_sound_design(console, work, env, source, source_digest):
    """Exercise new primary CLI workflows in each clean source installation.

    All generated files live in the disposable install workspace, never
    in the committed source archive. Exact hashes are compared within
    one environment; different numerical dependencies may differ.
    """
    def run(*args):
        return json.loads(_run([str(console), *map(str, args)], cwd=work, env=env).stdout)

    grains = work / "granular.wav"
    granular = run("granular", "--input", source, "--expected-sha256", source_digest,
                   "--frames", 2400, "--grain-frames", 128, "--hop-frames", 64,
                   "--stereo-spread", ".5", "--seed", 12, "--output", grains)
    grain_digest = _check_generated_pcm(granular, grains, (24000, 2, 2, 2400))
    if granular["source"].get("source_sha256") != source_digest:
        raise RuntimeError("Installed granular source digest mismatch")

    contact_path = work / "contact.wav"
    contact = run("contact-sound", "--material", "wood", "--excitation", "tap",
                  "--count", 2, "--event-ms", 80, "--interval-ms", 150,
                  "--sample-rate", 8000, "--output", contact_path)
    contact_digest = _check_generated_pcm(contact, contact_path, (8000, 2, 2, 1840))
    if len(contact["render"]["event_reports"]) != 2:
        raise RuntimeError("Installed contact event count mismatch")

    plan = work / "spatial-plan.json"
    plan.write_text(json.dumps({
        "sample_rate": 24000,
        "placements": [{"source_id": "rain", "trajectory": {
            "keys": [{"frame": 0, "position": {"x": 0, "y": 4}}]}}],
        "receiver": {"spacing_m": 0, "sound_speed": 320},
    }), encoding="utf-8")
    spatial_path = work / "spatial.wav"
    spatial = run("spatial-scene", "--plan", plan, "--source", f"rain={source}",
                  "--source-sha256", f"rain={source_digest}", "--output", spatial_path)
    spatial_digest = _check_generated_pcm(spatial, spatial_path, (24000, 2, 2, 12300))
    if (spatial["sources"]["rain"].get("source_sha256") != source_digest
            or any(p["truncated"] for p in spatial["render"]["paths"])):
        raise RuntimeError("Installed spatial propagation receipt mismatch")

    master_path = work / "master.wav"
    master = run("wav-master", grains, "--peak-only", "--peak-ceiling-dbfs", -3,
                 "--expected-sha256", grain_digest, "--output", master_path)
    master_digest = _check_generated_pcm(master, master_path, (24000, 2, 2, 2400))
    if (master.get("source_sha256") != grain_digest
            or master.get("encoded_peak_reverified") is not True
            or master["encoded_measurement"]["peak"]["estimated_peak"] > 10**(-3/20)):
        raise RuntimeError("Installed mastering encoded-peak verification mismatch")

    pack_plan = work / "pack-plan.json"
    pack_plan.write_text(json.dumps({
        "pack_id": "smoke-library", "seed": 7,
        "recipes": [{"asset_id": "rain", "frames": 2400, "variants": 2,
                     "tags": ["rain"]}],
    }), encoding="utf-8")
    pack_path = work / "library.zip"
    preview = run("sound-pack-plan", "--plan", pack_plan)
    if preview.get("asset_count") != 2 or preview.get("total_frames") != 4800:
        raise RuntimeError("Installed sound pack planning mismatch")
    created = run("sound-pack", "--plan", pack_plan, "--output", pack_path)
    verified = run("sound-pack-verify", pack_path, "--expected-sha256",
                   created["archive_sha256"], "--replay")
    listing = run("sound-pack-list", pack_path, "--tag", "rain")
    if listing.get("matched_assets") != 2:
        raise RuntimeError("Installed sound pack filtering mismatch")
    selected_path = work / "selected.wav"
    selected = run("sound-pack-select", pack_path, "--asset", "rain", "--variant", 2,
                   "--expected-sha256", created["archive_sha256"], "--output", selected_path)
    selected_digest = _check_pack_smoke(created, verified, selected, pack_path, selected_path)
    return {
        "granular_wav_sha256": grain_digest, "contact_wav_sha256": contact_digest,
        "spatial_wav_sha256": spatial_digest, "master_wav_sha256": master_digest,
        "sound_pack_sha256": created["archive_sha256"],
        "selected_wav_sha256": selected_digest, "sound_pack_replayed_assets": 2,
        "verified_installed_sound_design": True,
    }


def _sample_bank_pcm_oracle(path: Path, *, active_samples: int, amplitude: int):
    """Check installed WAV bytes with stdlib, independently of audio-core DSP."""
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth(),
                source.getnframes(), source.getcomptype()) != (8000, 1, 2, 4000, "NONE"):
            raise RuntimeError("Installed sample-bank PCM geometry mismatch")
        payload = source.readframes(4000)
    expected = amplitude.to_bytes(2, "little", signed=True) * active_samples
    expected += b"\x00\x00" * (4000 - active_samples)
    if payload != expected:
        raise RuntimeError("Installed sample-bank PCM differs from independent oracle")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _smoke_sample_bank(console, work, env):
    """Verify prepare -> render -> archive -> stems -> remix -> batch on installed source."""
    def run(*args):
        return json.loads(_run([str(console), "sample-bank", *map(str, args)],
                               cwd=work, env=env).stdout)

    def document(path, record):
        raw = (json.dumps(record, ensure_ascii=True, allow_nan=False, sort_keys=True,
                          separators=(",", ":")) + "\n").encode("ascii")
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    # Use known signed 16-bit PCM, not output from the engine under test.
    source_paths = {}
    source_flags = []
    capture_flags = []
    for key, amplitude in (("a", 8192), ("b", 4096)):
        path = work / f"sample-bank-{key}.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(8000)
            stream.writeframes(amplitude.to_bytes(2, "little", signed=True) * 100)
        source_paths[key] = path
        source_flags.extend(("--source", f"{key}={path}"))
        capture_flags.extend(("--expected-source",
                              f"{key}={hashlib.sha256(path.read_bytes()).hexdigest()}"))
    arrangement = work / "sample-bank-arrangement.json"
    arrangement_digest = document(arrangement, {
        "schema": "sonumio-sample-bank-sequence-v1",
        "tempo": {"ticks_per_quarter": 480,
                  "points": [{"tick": 0, "microseconds_per_quarter": 500000}]},
        "end_tick": 480, "channels": 1, "gain": 1,
        "patterns": [{"id": "p", "length_ticks": 480, "steps": [
            {"id": "a", "tick": 0, "slice_index": 0, "fade_frames": 0},
            {"id": "b", "tick": 0, "slice_index": 1, "fade_frames": 0},
        ]}],
        "placements": [{"id": "x", "pattern_id": "p", "start_tick": 0}],
    })
    project = work / "sample-bank-project.json"
    publication = run("prepare", arrangement, *source_flags, *capture_flags,
                      "--slice", "a:0:100", "--slice", "b:0:100",
                      "--expected-arrangement-sha256", arrangement_digest,
                      "--output-json", project)
    project_digest = hashlib.sha256(project.read_bytes()).hexdigest()
    if publication["document_sha256"] != project_digest or not publication["published"]:
        raise RuntimeError("Installed atomic project publication mismatch")
    prepared = json.loads(project.read_bytes())
    for item in prepared["sources"]:
        if (item["wav_sha256"] != hashlib.sha256(source_paths[item["id"]].read_bytes()).hexdigest()
                or not re.fullmatch(r"[a-f0-9]{64}", item["pcm_sha256"])):
            raise RuntimeError("Installed sample-bank source preparation mismatch")
    inspected = run("project", "inspect", project, *source_flags,
                    "--expected-project-sha256", project_digest)
    if not inspected["source_audio_verified"] or inspected["audio_rendered"]:
        raise RuntimeError("Installed sample-bank inspection provenance mismatch")
    wav = work / "sample-bank-render.wav"
    render = run("project", "render", project, wav, *source_flags,
                 "--expected-project-sha256", project_digest,
                 "--expected-schedule-sha256", inspected["schedule_sha256"])
    wav_digest = _sample_bank_pcm_oracle(wav, active_samples=100, amplitude=12288)
    if render["wav_sha256"] != wav_digest:
        raise RuntimeError("Installed sample-bank render receipt mismatch")
    replay = run("project", "verify", project, wav, *source_flags,
                 "--expected-wav-sha256", wav_digest)
    if replay != render:
        raise RuntimeError("Installed sample-bank WAV replay mismatch")

    bundle = work / "sample-bank-project.zip"
    created = run("archive", "create", project, bundle, *source_flags)
    verified = run("archive", "verify", bundle, "--expected-archive-sha256",
                   created["archive_sha256"])
    if (created != verified or not verified["replay_verified"]
            or verified["receipt"] != render
            or hashlib.sha256(bundle.read_bytes()).hexdigest() != created["archive_sha256"]):
        raise RuntimeError("Installed sample-bank project ZIP replay mismatch")

    stems = work / "sample-bank-stems.zip"
    captured = run("stems", "create", project, stems, *source_flags)
    structural = run("stems", "verify", stems, "--expected-archive-sha256",
                     captured["archive_sha256"])
    if (structural["original_source_replay_verified"]
            or not structural["member_pcm_verified"] or structural["stem_count"] != 2):
        raise RuntimeError("Installed stem structural provenance mismatch")
    replayed = run("stems", "verify", stems, "--project", project, *source_flags,
                   "--expected-archive-sha256", captured["archive_sha256"])
    if captured != replayed or not replayed["original_source_replay_verified"]:
        raise RuntimeError("Installed sample-bank original source replay mismatch")

    mix_path = work / "sample-bank-mix.json"
    template = run("mix", "template", stems, "--expected-archive-sha256",
                   captured["archive_sha256"], "--output-json", mix_path)
    mix_digest = hashlib.sha256(mix_path.read_bytes()).hexdigest()
    if not template["published"] or template["document_sha256"] != mix_digest:
        raise RuntimeError("Installed atomic mixer template publication mismatch")
    mix = json.loads(mix_path.read_bytes())
    remix_path = work / "sample-bank-remix.wav"
    remix = run("mix", "render", mix_path, stems, remix_path,
                "--expected-plan-bytes-sha256", mix_digest)
    remix_digest = _sample_bank_pcm_oracle(remix_path, active_samples=100, amplitude=12288)
    if remix["wav_sha256"] != remix_digest or remix["original_source_replay_verified"]:
        raise RuntimeError("Installed remix provenance or digest mismatch")
    if run("mix", "verify", mix_path, stems, remix_path,
           "--expected-wav-sha256", remix_digest) != remix:
        raise RuntimeError("Installed remix replay mismatch")
    analysis = run("mix-analysis", mix_path, stems, "--window-frames", 100)
    if (analysis["measurement"]["totals"]["peak"] != .375
            or analysis["archived_master_comparison"]["totals"]["difference_peak"] != 0
            or analysis["stems"]["peak_simultaneous_stems"] != 2):
        raise RuntimeError("Installed remix numerical analysis mismatch")

    batch_path = work / "sample-bank-batch.json"
    document(batch_path, {
        "schema": "sonumio-sample-bank-mix-batch-v1",
        "base": mix,
        "variants": [{"id": "quiet", "edit": {
            "schema": "sonumio-sample-bank-mix-edit-v1",
            "base_mix_sha256": remix["plan_sha256"],
            "commands": [{"op": "control", "kind": "bus", "id": "master",
                          "control": {"gain": .5}}],
        }}],
    })
    batch_archive = work / "sample-bank-batch.zip"
    batch = run("mix-batch", "create", batch_path, stems, batch_archive)
    if run("mix-batch", "verify", stems, batch_archive,
           "--expected-archive-sha256", batch["archive_sha256"]) != batch:
        raise RuntimeError("Installed alternate-mix batch replay mismatch")
    with zipfile.ZipFile(batch_archive) as archive:
        if archive.namelist() != ["batch.json", "mixes/baseline.wav", "mixes/quiet.wav",
                                 "receipt.json"]:
            raise RuntimeError("Installed alternate-mix archive member mismatch")
        if archive.read("mixes/baseline.wav") != remix_path.read_bytes():
            raise RuntimeError("Installed batch baseline differs from standalone remix")
        quiet = work / "sample-bank-quiet.wav"
        quiet.write_bytes(archive.read("mixes/quiet.wav"))
    quiet_digest = _sample_bank_pcm_oracle(quiet, active_samples=100, amplitude=6144)
    if not batch["independent_mix_replay_verified"] or batch["signature_verified"]:
        raise RuntimeError("Installed batch verification provenance mismatch")
    return {
        "verified_installed_sample_bank": True,
        "sample_bank_render_sha256": wav_digest,
        "sample_bank_archive_sha256": created["archive_sha256"],
        "sample_bank_stems_sha256": captured["archive_sha256"],
        "sample_bank_remix_sha256": remix_digest,
        "sample_bank_batch_sha256": batch["archive_sha256"],
        "sample_bank_quiet_sha256": quiet_digest,
    }


def _check_spectrum_smoke(report: dict, digest: str, destination: Path) -> None:
    """Check installed FFT report independently against actual PCM16 bytes."""
    import struct
    spectral = report["spectrum"]
    if (report.get("source_verified") is not True
            or report.get("source_sha256") != digest
            or spectral.get("frames") != 12000
            or spectral.get("fft_frames") != 256
            or spectral.get("channels") != 1
            or spectral.get("complete_blocks") != 46
            or spectral.get("padded_tail_frames") != 224):
        raise RuntimeError("Installed spectrum geometry or provenance mismatch")
    with wave.open(str(destination), "rb") as source:
        data = source.readframes(source.getnframes())
    expected = math.fsum(
        (sample / 32768.0) ** 2 for (sample,) in struct.iter_unpack("<h", data)
    ) / 12000
    channel = spectral["channel_spectra"][0]
    bins = channel["bin_mean_square"]
    if (len(bins) != 129 or any(not math.isfinite(x) or x < 0 for x in bins)
            or not math.isclose(math.fsum(bins), expected, rel_tol=1e-8, abs_tol=1e-12)
            or not math.isclose(channel["mean_square"], expected,
                                rel_tol=1e-8, abs_tol=1e-12)):
        raise RuntimeError("Installed spectrum failed independent PCM energy check")


def _check_demo_smoke(report: dict, destination: Path, version: str) -> None:
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    inspection = report["inspection"]
    if (report.get("software_version") != version
            or report.get("engine_id") != "procedural-sfx-v0"
            or report.get("seed") != 42
            or report.get("duration_seconds") != 12.0
            or report.get("original_model_inference") is not False
            or report.get("third_party_recordings_used") is not False
            or report.get("wav_sha256") != digest
            or report.get("bytes_written") != 576044
            or inspection.get("source_sha256") != digest
            or inspection.get("source_verified") is not True
            or inspection.get("signal_health", {}).get("clipping_fraction") != 0):
        raise RuntimeError("Installed demo provenance or signal contract mismatch")
    with wave.open(str(destination), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth(),
                source.getnframes()) != (24000, 1, 2, 288000):
            raise RuntimeError("Installed demo WAV geometry mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="Install and run the source candidate in a fresh venv")
    parser.add_argument("--expected-version", help="Require an exact numeric software version")
    args = parser.parse_args()
    candidate = resolve_candidate(args.expected_version)
    with tempfile.TemporaryDirectory(prefix="sonumio-source-gate-") as folder:
        work = Path(folder).resolve()
        archive = work / f"sonumio-{candidate.tag}-source.tar.gz"
        _make_archive(archive, candidate)
        result = _audit_archive(archive, candidate)
        zipped = work / f"sonumio-{candidate.tag}-source.zip"
        _make_archive(zipped, candidate, format="zip")
        zip_result = _audit_archive(zipped, candidate, format="zip")
        if (result['source_files'], result['source_bytes']) != (zip_result['source_files'], zip_result['source_bytes']):
            raise RuntimeError('Source archive formats disagree')
        result.update({'zip_archive_sha256': zip_result['archive_sha256'],
                       'both_source_formats_verified': True})
        if args.smoke:
            tar_smoke = _smoke_archive(archive, work / "tar-smoke", candidate)
            zip_smoke = _smoke_archive(zipped, work / "zip-smoke", candidate)
            result.update(tar_smoke)
            result["archive_install_smokes"] = {
                "tar.gz": tar_smoke, "zip": zip_smoke,
            }
            result["both_source_formats_installed"] = True
            # Dependency resolution is independent in each environment.
            # Do not assert identical hashes across different NumPy versions.
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
