"""End-to-end source-pinned take-selection publication and no-write failure tests."""
from hashlib import sha256
from pathlib import Path
import json
import pytest
from sonumio.midi_workstation.midi_take_comp_cli import main
from sonumio.midi_workstation.midi_take_comp import (
    CompTakeRef,CompSection,MidiCompPlan,encode_comp_plan,
)
from sonumio.midi_workstation.model import MidiFile,MidiTrack,MidiEvent,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def source_file(path,*,start=100,stop=200,pitch=60):
    notes=(MidiEvent.channel(0,0xc,0,12),
           MidiEvent.channel(start,0x9,0,pitch,100),
           MidiEvent.channel(stop,0x8,0,pitch,0))
    data=encode_smf(MidiFile(0,TimeDivision(480),(
        MidiTrack.from_events(notes,end=960),)))
    path.write_bytes(data)
    return sha256(data).hexdigest()


def material(tmp_path):
    source=tmp_path/'source.mid'
    first=tmp_path/'first.mid'
    second=tmp_path/'second.mid'
    s=source_file(source)
    a=source_file(first,start=120,stop=240)
    b=source_file(second,start=130,stop=250)
    p=MidiCompPlan(s,(CompTakeRef('take-a',a),CompTakeRef('take-b',b)),
                   (CompSection('take-a',0,0,50,300),))
    path=tmp_path/'plan.json';path.write_bytes(encode_comp_plan(p))
    return source,first,second,path,p


def arguments(command,source,first,second,plan):
    return [command,source,'--plan',plan,'--take',f'take-a:{first}',
            '--take',f'take-b:{second}']


def run(args,capsys):
    status=main([str(v) for v in args]);data=capsys.readouterr()
    return status,json.loads(data.out) if data.out else None,data.err


def test_plan_no_files_published(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);before={f.name:f.read_bytes() for f in tmp_path.iterdir()}
    code,result,err=run(arguments('plan',src,a,b,p),capsys)
    assert code==0 and not err and result['result']['inserted_take_notes']==1
    assert result['file_published'] is False
    assert {f.name:f.read_bytes() for f in tmp_path.iterdir()}==before


def test_apply_publishes_selected_notes(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);out=tmp_path/'merged.mid'
    code,result,err=run(arguments('apply',src,a,b,p)+['--output',out],capsys)
    assert code==0 and not err
    notes=[e for e in parse_smf(out.read_bytes()).midi.events if e.is_note_on]
    assert [(n.tick,n.data[0]) for n in notes]==[(120,60)]
    assert result['result']['output_sha256']==sha256(out.read_bytes()).hexdigest()


def test_apply_reproducible_from_same_inputs(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    one=tmp_path/'one.mid';two=tmp_path/'two.mid'
    for output in (one,two):
        assert run(arguments('apply',src,a,b,p)+['--output',output],capsys)[0]==0
    assert one.read_bytes()==two.read_bytes()


def test_missing_take_is_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    args=['apply',src,'--plan',p,'--take',f'take-a:{a}','--output',tmp_path/'out.mid']
    assert run(args,capsys)[0]==2
    assert not (tmp_path/'out.mid').exists()


def test_extra_take_is_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    args=arguments('apply',src,a,b,p)+['--take',f'unknown:{a}',
                                     '--output',tmp_path/'out.mid']
    assert run(args,capsys)[0]==2


def test_duplicate_take_declaration_is_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    args=arguments('plan',src,a,b,p)+['--take',f'take-a:{b}']
    assert run(args,capsys)[0]==2


def test_stale_take_digest_rejected_without_write(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    source_file(a,start=150,stop=270)
    out=tmp_path/'out.mid'
    rc,rep,err=run(arguments('apply',src,a,b,p)+['--output',out],capsys)
    assert rc==2 and rep is None and not out.exists()


def test_stale_source_digest_rejected_without_write(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);source_file(src,start=110,stop=210)
    out=tmp_path/'out.mid'
    rc,rep,err=run(arguments('apply',src,a,b,p)+['--output',out],capsys)
    assert rc==2 and rep is None and not out.exists()


def test_plan_digest_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    assert run(arguments('plan',src,a,b,p)+['--plan-sha256','f'*64],capsys)[0]==2


def test_source_digest_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    assert run(arguments('plan',src,a,b,p)+['--source-sha256','f'*64],capsys)[0]==2


def test_result_checksum_mismatch_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);out=tmp_path/'out.mid'
    rc,_,_=run(arguments('apply',src,a,b,p)+['--output',out,'--output-sha256','f'*64],capsys)
    assert rc==2 and not out.exists()


def test_existing_file_unmodified_without_overwrite(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'previous')
    rc,_,_=run(arguments('apply',src,a,b,p)+['--output',out],capsys)
    assert rc==2 and out.read_bytes()==b'previous'


def test_explicit_overwrite_with_cas_guard(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);out=tmp_path/'out.mid';out.write_bytes(b'previous')
    rc,_,_=run(arguments('apply',src,a,b,p)+['--output',out,'--overwrite',
                  '--previous-sha256','f'*64],capsys)
    assert rc==2 and out.read_bytes()==b'previous'
    rc,rep,_=run(arguments('apply',src,a,b,p)+['--output',out,'--overwrite',
               '--previous-sha256',sha256(b'previous').hexdigest()],capsys)
    assert rc==0 and rep and out.read_bytes()!=b'previous'


def test_output_cannot_alias_source(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);before=src.read_bytes()
    rc,_,_=run(arguments('apply',src,a,b,p)+['--output',src,'--overwrite'],capsys)
    assert rc==2 and src.read_bytes()==before


def test_output_cannot_alias_take(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);before=a.read_bytes()
    rc,_,_=run(arguments('apply',src,a,b,p)+['--output',a,'--overwrite'],capsys)
    assert rc==2 and a.read_bytes()==before


def test_output_cannot_alias_plan(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);before=p.read_bytes()
    rc,_,_=run(arguments('apply',src,a,b,p)+['--output',p,'--overwrite'],capsys)
    assert rc==2 and p.read_bytes()==before


def test_source_hardlink_alias_as_output_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);out=tmp_path/'alias.mid';out.hardlink_to(src)
    assert run(arguments('apply',src,a,b,p)+['--output',out,'--overwrite'],capsys)[0]==2
    assert out.read_bytes()==src.read_bytes()


def test_output_symlink_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);keep=tmp_path/'keep';keep.write_bytes(b'keep')
    out=tmp_path/'out.mid';out.symlink_to(keep)
    assert run(arguments('apply',src,a,b,p)+['--output',out,'--overwrite'],capsys)[0]==2
    assert keep.read_bytes()==b'keep'


def test_take_symlink_input_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path);link=tmp_path/'alias.mid';link.symlink_to(a)
    assert run(arguments('plan',src,link,b,p),capsys)[0]==2


def test_take_filename_extension_rejected(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    renamed=tmp_path/'first.txt';renamed.write_bytes(a.read_bytes())
    assert run(arguments('plan',src,renamed,b,p),capsys)[0]==2


def test_selected_take_program_change_is_not_silent(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    data=encode_smf(MidiFile(0,TimeDivision(480),(
      MidiTrack.from_events((MidiEvent.channel(0,0xc,0,30),
            MidiEvent.channel(120,0x9,0,60,100),
            MidiEvent.channel(240,0x8,0,60,0)),end=960),)))
    a.write_bytes(data)
    p.write_bytes(encode_comp_plan(MidiCompPlan(plan.source_sha256,
        (CompTakeRef('take-a',sha256(data).hexdigest()),plan.takes[1]),plan.sections)))
    assert run(arguments('plan',src,a,b,p),capsys)[0]==2


def test_boundary_note_failure_does_not_publish(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    modified=MidiCompPlan(plan.source_sha256,plan.takes,
                (CompSection('take-a',0,0,150,300),))
    p.write_bytes(encode_comp_plan(modified))
    out=tmp_path/'out.mid'
    assert run(arguments('apply',src,a,b,p)+['--output',out],capsys)[0]==2
    assert not out.exists()


def test_data_files_remain_unmodified_after_apply(tmp_path,capsys):
    src,a,b,p,plan=material(tmp_path)
    originals=[f.read_bytes() for f in (src,a,b,p)]
    assert run(arguments('apply',src,a,b,p)+['--output',tmp_path/'out.mid'],capsys)[0]==0
    assert originals==[f.read_bytes() for f in (src,a,b,p)]
