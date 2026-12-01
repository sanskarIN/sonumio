"""Verify installed production command registration and release-candidate checks.

Run only on a reviewed local checkout. This complements (does not replace)
the source_release_gate.py archive verification. No remote Git operations,
tags, releases, package uploads or model publication are performed.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})\Z")
OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
ENTRYPOINTS = {
    "sonumio-sequence": "sonumio.audio_core.sample_sequence_cli:main",
    "sonumio-sample-project": "sonumio.audio_core.sample_project_cli:main",
    "sonumio-instrument": "sonumio.audio_core.sample_instrument_cli:main",
    "sonumio-instrument-studio": "sonumio.audio_core.sample_studio_server:main",
    "sonumio-clips": "sonumio.audio_core.sample_clip_cli:main",
    "sonumio-clip-studio": "sonumio.audio_core.sample_clip_studio_server:main",
}
STUDIO_FILES = ("index.html", "studio.css", "main.mjs", "client.mjs", "contract.mjs", "editor.mjs", "plots.mjs")
MAX_LOG_TAIL = 12000


class CandidateError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    command: tuple[str, ...]
    cwd: str = "."
    timeout: int = 1800


@dataclass(frozen=True, slots=True)
class Result:
    name: str
    returncode: int | None
    status: str
    log_tail: str
    log_sha256: str


def _git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(["git", *args], cwd=root, check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
    except (subprocess.SubprocessError, OSError) as exc:
        raise CandidateError("Cannot read local Git candidate") from exc
    return result.stdout.strip()


def assert_pinned(root: Path, commit: str) -> None:
    if type(commit) is not str or OID.fullmatch(commit) is None:
        raise CandidateError("Supply a full lowercase candidate commit hash")
    if _git(root, "rev-parse", "--verify", "HEAD^{commit}") != commit:
        raise CandidateError("HEAD differs from the reviewed candidate")
    if _git(root, "status", "--porcelain", "--untracked-files=all"):
        raise CandidateError("Candidate checkout must be clean; review or remove untracked changes")


def _python_version(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)]
    if len(values) != 1 or not isinstance(values[0], ast.Constant) or type(values[0].value) is not str:
        raise CandidateError("Expected one literal package version")
    return values[0].value


def inspect_metadata(root: Path, version: str) -> dict:
    if type(version) is not str or VERSION.fullmatch(version) is None:
        raise CandidateError("Expected numeric source version")
    try:
        with (root / "pyproject.toml").open("rb") as stream:
            project = tomllib.load(stream)["project"]
        web = json.loads((root / "web/package.json").read_text(encoding="utf-8"))
        actual = (project["version"], _python_version(root / "src/sonumio/__init__.py"), web["version"])
        if actual != (version, version, version):
            raise CandidateError(f"Python and private web versions do not match {version}: {actual}")
        if project.get("name") != "sonumio" or project.get("license") != "Apache-2.0" or web.get("private") is not True:
            raise CandidateError("Unexpected package identity, license or web publishing status")
        for name, target in ENTRYPOINTS.items():
            if project.get("scripts", {}).get(name) != target:
                raise CandidateError(f"Missing or incorrect production entry point: {name}")
            module, function = target.split(":")
            path = root / "src" / (module.replace(".", "/") + ".py")
            parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            if not any(isinstance(node, ast.FunctionDef) and node.name == function for node in parsed.body):
                raise CandidateError(f"Missing entry function: {target}")
        studio = root / "web/instrument-studio"
        assets = {}
        for filename in STUDIO_FILES:
            path = studio / filename
            if not path.is_file() or path.is_symlink():
                raise CandidateError(f"Missing regular studio asset: {filename}")
            data = path.read_bytes()
            if not 0 < len(data) <= 512 * 1024:
                raise CandidateError(f"Studio asset size outside bounds: {filename}")
            data.decode("utf-8")
            assets[filename] = hashlib.sha256(data).hexdigest()
        if not list((studio / "tests").glob("*.test.mjs")):
            raise CandidateError("Missing instrument studio tests")
        clip_studio = root / "web/clip-studio"
        for filename in STUDIO_FILES:
            path = clip_studio / filename
            if not path.is_file() or path.is_symlink():
                raise CandidateError(f"Missing regular clip studio asset: {filename}")
            data = path.read_bytes()
            if not 0 < len(data) <= 512 * 1024:
                raise CandidateError(f"Clip studio asset size outside bounds: {filename}")
            data.decode("utf-8")
            assets["clip-studio/" + filename] = hashlib.sha256(data).hexdigest()
        if not list((clip_studio / "tests").glob("*.test.mjs")):
            raise CandidateError("Missing clip studio tests")
    except (OSError, KeyError, ValueError, SyntaxError, TypeError) as exc:
        raise CandidateError(f"Cannot inspect source metadata: {exc}") from exc
    return {"version": version, "entrypoints": dict(ENTRYPOINTS), "studio_assets": assets,
            "web_private": True, "source_only": True}


def checks(root: Path, version: str) -> tuple[Check, ...]:
    """Build a fixed command list; no shell interpolation or user commands."""
    python = sys.executable
    node = shutil.which("node") or "node"
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm") or "npm"
    studio_tests = tuple(str(path.relative_to(root)) for path in sorted((root / "web/instrument-studio/tests").glob("*.test.mjs")))
    installed = (
        "from importlib.metadata import distribution; import sonumio; "
        f"d=distribution('sonumio'); assert d.version == sonumio.__version__ == {version!r}; "
        f"expected={ENTRYPOINTS!r}; actual={{e.name:e.value for e in d.entry_points if e.group=='console_scripts'}}; "
        "assert all(actual.get(k)==v for k,v in expected.items()); "
        "assert all(callable(e.load()) for e in d.entry_points if e.group=='console_scripts' and e.name in expected)"
    )
    commands = [Check("installed-entrypoints", (python, "-I", "-c", installed), timeout=60)]
    for name, target in ENTRYPOINTS.items():
        module = target.split(":")[0]
        commands.append(Check(name + "-help", (python, "-I", "-m", module, "--help"), timeout=60))
    commands.extend((
        Check("studio-assets", (python, "-I", "-m", "sonumio.audio_core.sample_studio_server", "--check", "--studio-dir", str(root / "web/instrument-studio")), timeout=60),
        Check("clip-studio-assets", (python, "-I", "-m", "sonumio.audio_core.sample_clip_studio_server", "--check", "--studio-dir", str(root / "web/clip-studio")), timeout=60),
        Check("clip-studio-js", (npm, "run", "test:clips"), cwd="web", timeout=300),
        Check("python-regression", (python, "-m", "pytest", "-q")),
        Check("instrument-studio-js", (node, "--test", *studio_tests), timeout=300),
        Check("web-tests", (npm, "run", "test"), cwd="web", timeout=600),
        Check("web-build", (npm, "run", "build"), cwd="web", timeout=600),
        Check("source-archive-smoke", (python, "scripts/source_release_gate.py", "--expected-version", version, "--smoke"), timeout=1800),
    ))
    return tuple(commands)


def run_check(root: Path, check: Check) -> Result:
    # Stream subprocess output to a disposable file instead of retaining an
    # unbounded console buffer in memory. The report includes a bounded tail.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryFile() as output:
        status = "failed"
        code = None
        try:
            process = subprocess.run(check.command, cwd=root / check.cwd, env=env,
                                     stdout=output, stderr=subprocess.STDOUT, timeout=check.timeout)
            code = process.returncode
            status = "passed" if code == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
        except OSError as exc:
            status = "unavailable"
            output.write(str(exc).encode("utf-8", errors="replace"))
        output.flush()
        output.seek(0)
        digest = hashlib.sha256()
        while block := output.read(1024 * 1024):
            digest.update(block)
        length = output.tell()
        output.seek(max(0, length - MAX_LOG_TAIL))
        tail = output.read().decode("utf-8", errors="replace")
    return Result(check.name, code, status, tail, digest.hexdigest())


def verify_candidate(root: Path, commit: str, version: str, *, run: bool) -> dict:
    assert_pinned(root, commit)
    metadata = inspect_metadata(root, version)
    results = []
    if run:
        for check in checks(root, version):
            result = run_check(root, check)
            results.append(asdict(result))
            assert_pinned(root, commit)
            if result.status != "passed":
                break
    assert_pinned(root, commit)
    required = tuple(c.name for c in checks(root, version))
    ready = run and tuple(row["name"] for row in results) == required and all(row["status"] == "passed" for row in results)
    return {"protocol": "sonumio-production-candidate-v1", "commit": commit, "metadata": metadata,
            "required_checks": required, "results": results, "local_checks_passed": ready,
            "remote_ci_verified": False, "browser_verified": False, "release_authorized": False,
            "published": False}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--run", action="store_true", help="Run the full local candidate checks; otherwise inspect metadata only")
    args = parser.parse_args(argv)
    try:
        report = verify_candidate(ROOT, args.expected_commit, args.expected_version, run=args.run)
    except CandidateError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["local_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
