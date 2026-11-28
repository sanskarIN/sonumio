"""CLI semantic patch safety, revisions, digest pins and atomic merge tests."""
from hashlib import sha256
from pathlib import Path
import json
import pytest
from sonumio.midi_workstation.midi_event_patch_cli import main
from sonumio.midi_workstation.midi_event_patch import (
    MidiEventPatch,EventPatchOperation,event_sha,encode_event_patch,decode_event_patch,
)
from sonumio.midi_workstation.model import MidiFile,MidiTrack,MidiEvent,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def material(tmp_path):
    events=(MidiEvent.channel(20,0x9,0,60,99),
            MidiEvent.channel(100,0x8,0,60,0),
            MidiEvent.channel(150,0x9,0,64,99),
            MidiEvent.channel(250,0x8,0,64,0))
    midi=MidiFile(0,TimeDivision(480),(MidiTrack.from_events(events,end=480),))
    raw=encode_smf(midi)
    src=tmp_path/'source.mid';src.write_bytes(raw)
    snap=parse_smf(raw)
    a=MidiEventPatch(snap.sha256,(EventPatchOperation(0,0,'replace',
                   event_sha(snap.midi.tracks[0].events[0]),
                   MidiEvent.channel(20,0x9,0,60,81)),))
    b=MidiEventPatch(snap.sha256,(EventPatchOperation(0,2,'replace',
                   event_sha(snap.midi.tracks[0].events[2]),
                   MidiEvent.channel(150,0x9,0,64,88)),))
    left=tmp_path/'left.json';right=tmp_path/'right.json'
    left.write_bytes(encode_event_patch(a));right.write_bytes(encode_event_patch(b))
    return src,left,right


def run(args,capsys):
    code=main([str(x) for x in args]);s=capsys.readouterr()
    return code,json.loads(s.out) if s.out else None,s.err


def test_dry_run_is_readonly(tmp_path,capsys):
    src,a,b=material(tmp_path)
    before={x.name:x.read_bytes() for x in tmp_path.iterdir()}
    rc,report,err=run(['plan',src,'--patch',a],capsys)
    assert rc==0 and not err and not report['output_published']
    assert report['receipt']['replaced']==1
    assert {x.name:x.read_bytes() for x in tmp_path.iterdir()}==before


def test_apply_changes_note_velocity_only(tmp_path,capsys):
    src,a,b=material(tmp_path);out=tmp_path/'out.mid'
    rc,report,err=run(['apply',src,'--patch',a,'--output',out],capsys)
    assert rc==0 and not err
    assert [e.data[1] for e in parse_smf(out.read_bytes()).midi.events if e.is_note_on]==[81,99]
    assert report['publication']['output_sha256']==sha256(out.read_bytes()).hexdigest()


def test_merge_builds_canonical_nonconflicting_json(tmp_path,capsys):
    src,a,b=material(tmp_path);output=tmp_path/'merged.json'
    rc,report,err=run(['merge','--left',a,'--right',b,'--output',output],capsys)
    assert rc==0 and not err
    merged=decode_event_patch(output.read_bytes())
    assert len(merged.operations)==2
    assert merged.sha256==report['merged_patch_sha256']
    out=tmp_path/'composed.mid'
    rc,rep,err=run(['apply',src,'--patch',output,'--output',out],capsys)
    assert rc==0 and not err
    assert [e.data[1] for e in parse_smf(out.read_bytes()).midi.events if e.is_note_on]==[81,88]


def test_merge_with_conflicting_source_event_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);output=tmp_path/'merged.json'
    b.write_bytes(a.read_bytes())
    rc,rep,err=run(['merge','--left',a,'--right',b,'--output',output],capsys)
    assert rc==2 and rep is None and not output.exists()


def test_bad_source_digest_is_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path)
    rc,rep,err=run(['plan',src,'--patch',a,'--source-sha256','f'*64],capsys)
    assert rc==2 and rep is None


def test_bad_patch_digest_is_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path)
    rc,rep,err=run(['plan',src,'--patch',a,'--patch-sha256','f'*64],capsys)
    assert rc==2 and rep is None


def test_bad_output_digest_refused_before_publication(tmp_path,capsys):
    src,a,b=material(tmp_path);out=tmp_path/'out.mid'
    rc,rep,err=run(['apply',src,'--patch',a,'--output',out,
                    '--output-sha256','f'*64],capsys)
    assert rc==2 and rep is None and not out.exists()


def test_default_no_clobber(tmp_path,capsys):
    src,a,b=material(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'keep')
    rc,rep,err=run(['apply',src,'--patch',a,'--output',out],capsys)
    assert rc==2 and rep is None and out.read_bytes()==b'keep'


def test_explicit_overwrite_checks_previous_target_digest(tmp_path,capsys):
    src,a,b=material(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'keep')
    assert run(['apply',src,'--patch',a,'--output',out,'--overwrite',
                '--previous-sha256','f'*64],capsys)[0]==2
    assert out.read_bytes()==b'keep'
    rc,rep,err=run(['apply',src,'--patch',a,'--output',out,'--overwrite',
                  '--previous-sha256',sha256(b'keep').hexdigest()],capsys)
    assert rc==0 and rep


def test_source_output_alias_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);before=src.read_bytes()
    assert run(['apply',src,'--patch',a,'--output',src,'--overwrite'],capsys)[0]==2
    assert src.read_bytes()==before


def test_patch_output_alias_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);before=a.read_bytes()
    assert run(['apply',src,'--patch',a,'--output',a,'--overwrite'],capsys)[0]==2
    assert a.read_bytes()==before


def test_merge_left_output_alias_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);before=a.read_bytes()
    assert run(['merge','--left',a,'--right',b,'--output',a,'--overwrite'],capsys)[0]==2
    assert a.read_bytes()==before


def test_merge_right_output_alias_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);before=b.read_bytes()
    assert run(['merge','--left',a,'--right',b,'--output',b,'--overwrite'],capsys)[0]==2
    assert b.read_bytes()==before


def test_source_symlink_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);link=tmp_path/'link.mid';link.symlink_to(src)
    assert run(['plan',link,'--patch',a],capsys)[0]==2


def test_output_symlink_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);safe=tmp_path/'safe';safe.write_bytes(b'keep')
    out=tmp_path/'out.mid';out.symlink_to(safe)
    assert run(['apply',src,'--patch',a,'--output',out,'--overwrite'],capsys)[0]==2
    assert safe.read_bytes()==b'keep'


def test_output_hardlink_to_source_rejected(tmp_path,capsys):
    src,a,b=material(tmp_path);out=tmp_path/'copy.mid';out.hardlink_to(src)
    assert run(['apply',src,'--patch',a,'--output',out,'--overwrite'],capsys)[0]==2
    assert out.read_bytes()==src.read_bytes()


def test_repeatable_output_from_same_source_patch(tmp_path,capsys):
    src,a,b=material(tmp_path);one=tmp_path/'one.mid';two=tmp_path/'two.mid'
    for output in (one,two):
        assert run(['apply',src,'--patch',a,'--output',output],capsys)[0]==0
    assert one.read_bytes()==two.read_bytes()


def test_malformed_patch_json_fails_before_output(tmp_path,capsys):
    src,a,b=material(tmp_path);a.write_bytes(b'{"malformed":true}')
    out=tmp_path/'out.mid'
    assert run(['apply',src,'--patch',a,'--output',out],capsys)[0]==2
    assert not out.exists()


def test_merge_rejects_identical_input_files(tmp_path,capsys):
    src,a,b=material(tmp_path)
    assert run(['merge','--left',a,'--right',a,'--output',tmp_path/'x.json'],capsys)[0]==2
