"""Local readonly bar-navigation CLI and checksum-pinned JSON publication."""
import json
from hashlib import sha256
from pathlib import Path
import pytest

from sonumio.midi_workstation.midi_meter_grid_cli import main
from sonumio.midi_workstation.model import MidiFile,MidiEvent,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf


def sources(tmp_path):
    def file(name,meter):
        events=(MidiEvent.meta(0,0x58,bytes((meter,2,24,8))),)
        midi=MidiFile(0,TimeDivision(480),(MidiTrack.from_events(events,end=5760),))
        out=tmp_path/name;out.write_bytes(encode_smf(midi));return out
    return file('a.mid',4),file('b.mid',3)


def run(args,capsys):
    rc=main(list(map(str,args)))
    result=capsys.readouterr()
    return rc,json.loads(result.out) if result.out else None,result.err


def test_inspect_has_no_mutation(tmp_path,capsys):
    a,b=sources(tmp_path);before=a.read_bytes()
    rc,res,err=run(['inspect',a],capsys)
    assert rc==0 and not err
    assert res['total_bars']==3
    assert a.read_bytes()==before


def test_bar_list_pagination(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,_=run(['bars',a,'--first',2,'--limit',1],capsys)
    assert rc==0
    assert [x['number'] for x in res['bars']]==[2]
    assert res['next_bar']==3


def test_locate_returns_exact_beat_fraction(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,_=run(['locate',a,'--tick',2880],capsys)
    assert rc==0 and res['location']['bar']==2
    assert res['location']['beat_numerator']==2


def test_snap_is_explicit_and_readonly(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,_=run(['snap',a,'--tick',710,'--unit','beat'],capsys)
    assert rc==0 and res['snapped_tick']==480
    assert res['shift_ticks']==-230


def test_snap_ceil_rounds_forward(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,_=run(['snap',a,'--tick',710,'--rounding','ceil'],capsys)
    assert rc==0 and res['snapped_tick']==960


def test_compare_two_meters_without_changing_source(tmp_path,capsys):
    a,b=sources(tmp_path);before=(a.read_bytes(),b.read_bytes())
    rc,res,_=run(['compare',a,'--other',b,'--ticks',0,1440,2880,5000],capsys)
    assert rc==0 and res['changed_positions']>=1
    assert (a.read_bytes(),b.read_bytes())==before


def test_bad_digest_fails_closed(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,err=run(['inspect',a,'--source-sha256','f'*64],capsys)
    assert rc==2 and res is None and err


def test_compare_bad_source_pin_rejected(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,err=run(['compare',a,'--other',b,'--other-sha256','f'*64,
                    '--ticks',0,480],capsys)
    assert rc==2 and res is None


def test_json_publication_and_bytes_sha(tmp_path,capsys):
    a,b=sources(tmp_path);out=tmp_path/'inspection.json'
    rc,res,err=run(['inspect',a,'--json-output',out],capsys)
    assert rc==0 and not err
    assert res['publication']['output_sha256']==sha256(out.read_bytes()).hexdigest()
    assert json.loads(out.read_text())==res['inspection']


def test_json_output_existing_fails_closed(tmp_path,capsys):
    a,b=sources(tmp_path);out=tmp_path/'inspection.json';out.write_bytes(b'keep')
    rc,res,err=run(['inspect',a,'--json-output',out],capsys)
    assert rc==2 and res is None and out.read_bytes()==b'keep'


def test_json_output_source_alias_rejected(tmp_path,capsys):
    a,b=sources(tmp_path);before=a.read_bytes()
    rc,res,err=run(['inspect',a,'--json-output',a,'--overwrite'],capsys)
    assert rc==2 and res is None and a.read_bytes()==before


def test_json_output_symlink_rejected(tmp_path,capsys):
    a,b=sources(tmp_path);other=tmp_path/'safe';other.write_bytes(b'keep')
    link=tmp_path/'out.json';link.symlink_to(other)
    rc,res,err=run(['inspect',a,'--json-output',link,'--overwrite'],capsys)
    assert rc==2 and res is None and other.read_bytes()==b'keep'


def test_json_output_hardlink_alias_rejected(tmp_path,capsys):
    a,b=sources(tmp_path);out=tmp_path/'copy.json';out.hardlink_to(a)
    rc,res,err=run(['inspect',a,'--json-output',out,'--overwrite'],capsys)
    assert rc==2 and res is None and out.read_bytes()==a.read_bytes()


def test_no_output_digest_without_path(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,err=run(['inspect',a,'--output-sha256','f'*64],capsys)
    assert rc==2 and res is None


def test_clipped_meter_bar_returns_correct_count(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,err=run(['inspect',b],capsys)
    assert rc==0 and res['total_bars']==4


def test_compare_rejects_unsorted_ticks(tmp_path,capsys):
    a,b=sources(tmp_path)
    rc,res,err=run(['compare',a,'--other',b,'--ticks',10,0],capsys)
    assert rc==2 and res is None
