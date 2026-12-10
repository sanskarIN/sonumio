"""Independent source-install smoke oracle and installed command integration."""
import subprocess
import sys
import wave

import pytest

from scripts import source_release_gate as gate


def test_oracle_rejects_changed_samples_and_wrong_geometry(tmp_path):
    path = tmp_path / "oracle.wav"
    def write(rate, active):
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(rate)
            stream.writeframes((8192).to_bytes(2, "little") * active +
                               b"\x00\x00" * (4000-active))
    write(8000, 100)
    assert len(gate._sample_bank_pcm_oracle(path, active_samples=100, amplitude=8192)) == 64
    write(8000, 99)
    with pytest.raises(RuntimeError, match="oracle"):
        gate._sample_bank_pcm_oracle(path, active_samples=100, amplitude=8192)
    write(16000, 100)
    with pytest.raises(RuntimeError, match="geometry"):
        gate._sample_bank_pcm_oracle(path, active_samples=100, amplitude=8192)


def test_complete_sample_bank_smoke_using_current_package(tmp_path, monkeypatch):
    # Exercise the exact source gate workflow with real subprocesses, not
    # mocked render receipts. The release gate itself uses fresh installs.
    import os
    import sonumio
    from pathlib import Path
    package_parent = str(Path(sonumio.__file__).resolve().parent.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = package_parent
    original = gate._run

    def run(args, *, cwd, env=None):
        assert args[0] == "test-console"
        return original([sys.executable, "-m", "sonumio.cli", *args[1:]],
                        cwd=cwd, env=env)

    monkeypatch.setattr(gate, "_run", run)
    result = gate._smoke_sample_bank("test-console", tmp_path, env)
    assert result["verified_installed_sample_bank"]
    assert result["sample_bank_render_sha256"] == result["sample_bank_remix_sha256"]
    assert result["sample_bank_quiet_sha256"] != result["sample_bank_render_sha256"]
