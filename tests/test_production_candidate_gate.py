from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

path = Path(__file__).resolve().parents[1] / "scripts/production_candidate_gate.py"
spec = importlib.util.spec_from_file_location("production_candidate_gate", path)
gate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path
    (root / "src/sonumio/audio_core").mkdir(parents=True)
    (root / "src/sonumio/__init__.py").write_text('__version__ = "0.0.4"\n', encoding="utf-8")
    lines = ['[project]', 'name = "sonumio"', 'version = "0.0.4"', 'license = "Apache-2.0"', '[project.scripts]']
    for name, target in gate.ENTRYPOINTS.items():
        lines.append(f'{name} = "{target}"')
        module, fn = target.split(":")
        (root / "src" / (module.replace(".", "/") + ".py")).write_text(f'def {fn}():\n    return 0\n', encoding="utf-8")
    (root / "pyproject.toml").write_text("\n".join(lines)+"\n", encoding="utf-8")
    studio = root / "web/instrument-studio"
    (studio / "tests").mkdir(parents=True)
    (root / "web/package.json").write_text(json.dumps({"version":"0.0.4","private":True}),encoding="utf-8")
    for file in gate.STUDIO_FILES: (studio/file).write_text(file, encoding="utf-8")
    (studio / "tests/test.test.mjs").write_text('// test fixture\n',encoding="utf-8")
    clip = root / "web/clip-studio"
    (clip / "tests").mkdir(parents=True)
    for file in gate.STUDIO_FILES:
        (clip / file).write_text(file, encoding="utf-8")
    (clip / "tests/test.test.mjs").write_text("// clip fixture\n", encoding="utf-8")
    git(root,"init","-q");git(root,"add",".")
    git(root,"-c","user.name=Local fixture","-c","user.email=fixture@example.invalid","commit","-qm","fixture")
    return root,git(root,"rev-parse","HEAD")


def test_metadata_only_never_approves(candidate):
    root,commit=candidate
    result=gate.verify_candidate(root,commit,"0.0.4",run=False)
    assert result['metadata']['version']=='0.0.4'
    assert set(result['metadata']['entrypoints'])==set(gate.ENTRYPOINTS)
    assert len(result['metadata']['studio_assets'])==14
    assert not result['local_checks_passed'] and not result['published'] and not result['release_authorized']


@pytest.mark.parametrize('version',['0.0.3','0.0.5','00.0.4','0.0.4-beta','4',None])
def test_invalid_or_mismatched_version(candidate,version):
    with pytest.raises(gate.CandidateError):gate.inspect_metadata(candidate[0],version)


def test_wrong_commit_or_dirty_checkout(candidate):
    root,commit=candidate
    for wrong in ('main','0'*40,commit[:7]):
        with pytest.raises(gate.CandidateError):gate.assert_pinned(root,wrong)
    (root/'untracked.txt').write_text('untracked')
    with pytest.raises(gate.CandidateError,match='clean'):gate.assert_pinned(root,commit)


def test_entrypoint_source_and_private_web_metadata(candidate):
    root,_=candidate
    path=root/'src/sonumio/audio_core/sample_clip_cli.py'
    original=path.read_text();path.write_text('def wrong(): pass\n')
    with pytest.raises(gate.CandidateError,match='entry function'):gate.inspect_metadata(root,'0.0.4')
    path.write_text(original)
    (root/'web/package.json').write_text('{"version":"0.0.4","private":false}')
    with pytest.raises(gate.CandidateError,match='identity'):gate.inspect_metadata(root,'0.0.4')


def test_result_fail_closed_and_stops_at_first_failed_check(candidate,monkeypatch):
    root,commit=candidate;seen=[]
    def run(root,check):
        seen.append(check.name)
        return gate.Result(check.name,1,'failed','error','0'*64)
    monkeypatch.setattr(gate,'run_check',run)
    result=gate.verify_candidate(root,commit,'0.0.4',run=True)
    assert len(seen)==1 and not result['local_checks_passed']


def test_all_local_checks_still_require_remote_ci_and_owner(candidate,monkeypatch):
    root,commit=candidate
    monkeypatch.setattr(gate,'run_check',lambda root,check:gate.Result(check.name,0,'passed','','0'*64))
    result=gate.verify_candidate(root,commit,'0.0.4',run=True)
    assert result['local_checks_passed'] and not result['remote_ci_verified'] and not result['release_authorized']


def test_check_changing_checkout_refused(candidate,monkeypatch):
    root,commit=candidate
    def run(root,check):
        (root/'untracked.txt').write_text('mutation')
        return gate.Result(check.name,0,'passed','','0'*64)
    monkeypatch.setattr(gate,'run_check',run)
    with pytest.raises(gate.CandidateError,match='clean'):gate.verify_candidate(root,commit,'0.0.4',run=True)


def test_actual_subprocess_status_tail_digest(tmp_path):
    c=gate.Check('ok',(sys.executable,'-c','print("x" * 20000)'),timeout=10)
    result=gate.run_check(tmp_path,c)
    assert result.status=='passed' and len(result.log_tail)==gate.MAX_LOG_TAIL
    import hashlib
    assert result.log_sha256==hashlib.sha256(b'x'*20000+b'\n').hexdigest()
    failed=gate.run_check(tmp_path,replace(c,command=(sys.executable,'-c','raise SystemExit(4)')))
    assert failed.status=='failed' and failed.returncode==4
    missing=gate.run_check(tmp_path,replace(c,command=(str(tmp_path/'missing-executable'),)))
    assert missing.status=='unavailable'
