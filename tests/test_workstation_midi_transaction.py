"""Reproducible atomic transactions spanning conductor/automation/take/clip APIs."""
from dataclasses import replace
from hashlib import sha256
import json
import random
import pytest

from sonumio.midi_workstation.automation_lanes import (
    AutomationLane, AutomationPoint, AutomationPlan, encode_automation_plan,
)
from sonumio.midi_workstation.automation_render import apply_automation
from sonumio.midi_workstation.contracts import (
    MidiWorkstationError, MidiIntegrityError, MidiFormatError, MidiLimitError,
)
from sonumio.midi_workstation.midi_conductor import (
    ConductorEditPlan, ConductorOperation, encode_conductor_plan, edit_conductor,
)
from sonumio.midi_workstation.midi_regions import (
    MidiRegionExtractOptions, MidiRegionPasteOptions, encode_region,
    extract_midi_region,paste_midi_region,
)
from sonumio.midi_workstation.midi_take import (
    MidiTake,TakeEvent,encode_take,import_take,
)
from sonumio.midi_workstation.midi_transaction import (
    PROTOCOL,TransactionStep,MidiTransactionPlan,
    encode_transaction_plan,decode_transaction_plan,run_midi_transaction,
)
from sonumio.midi_workstation.model import MidiEvent,MidiFile,MidiTrack,TimeDivision
from sonumio.midi_workstation.smf import encode_smf,parse_smf


def e(t,k,ch,*args):return MidiEvent.channel(t,k,ch,*args)


def source(*tracks,end=1920):
    if not tracks:
        tracks=((MidiEvent.meta(0,0x51,(500000).to_bytes(3,'big')),
                 e(10,0x9,0,60,80),e(100,0x8,0,60,0)),)
    mid=MidiFile(0 if len(tracks)==1 else 1,TimeDivision(480),
                 tuple(MidiTrack.from_events(tuple(t),end=end) for t in tracks))
    return parse_smf(encode_smf(mid))


def conductor(snapshot,tempo=250000):
    edit=ConductorEditPlan(snapshot.sha256,0,(ConductorOperation(0,'tempo','set',
                               tempo_us_per_quarter=tempo),))
    return TransactionStep('tempo','conductor',snapshot.sha256,encode_conductor_plan(edit))


def automation(snapshot):
    lane=AutomationLane(0,0,'cc',7,'linear',20,(AutomationPoint(120,5),AutomationPoint(160,95)))
    plan=AutomationPlan(snapshot.sha256,(lane,))
    return TransactionStep('volume','automation',snapshot.sha256,encode_automation_plan(plan))


def take(snapshot):
    # Microseconds are relative to 250k/quarter tempo in second stage.
    captured=MidiTake(snapshot.sha256,0,0,200,960,0,'overdub','reject',(
        TakeEvent(250000,e(0,0x9,0,70,100).status,e(0,0x9,0,70,100).data),
        TakeEvent(300000,e(0,0x8,0,70,0).status,e(0,0x8,0,70,0).data),
    ))
    return TransactionStep('recorded-take','take',snapshot.sha256,encode_take(captured))


def clip_from(snapshot):
    return extract_midi_region(snapshot,MidiRegionExtractOptions(0,0,0,120,include_controls=False))


def clip_step(snapshot,clip):
    options=MidiRegionPasteOptions(snapshot.sha256,0,2,1100,transpose=2,policy='overdub')
    from dataclasses import asdict
    return TransactionStep('clip-overlay','clip_paste',snapshot.sha256,
                           encode_region(clip),placement=asdict(options))


def stage_result(snapshot,step):
    return run_midi_transaction(snapshot,MidiTransactionPlan(snapshot.sha256,(step,)))


def test_single_stage_transaction_matches_direct_api():
    src=source()
    step=conductor(src)
    output=stage_result(src,step)
    direct=edit_conductor(src,ConductorEditPlan(src.sha256,0,(
        ConductorOperation(0,'tempo','set',tempo_us_per_quarter=250000),)))
    assert output.binary==direct.raw
    assert output.receipt.output_sha256==direct.receipt.output_sha256
    assert output.receipt.as_dict()['remote_publication'] is False


def test_conductor_then_automation_chain():
    base=source()
    first=conductor(base)
    head=stage_result(base,first)
    mid=parse_smf(head.binary)
    second=automation(mid)
    tx=MidiTransactionPlan(base.sha256,(first,second))
    result=run_midi_transaction(base,tx)
    direct=apply_automation(mid,AutomationPlan(mid.sha256,(
       AutomationLane(0,0,'cc',7,'linear',20,
                      (AutomationPoint(120,5),AutomationPoint(160,95))),)))
    assert result.binary==direct.binary
    assert len(result.receipt.stages)==2
    assert result.receipt.stages[0].output_sha256==result.receipt.stages[1].input_sha256


def test_four_stage_atomic_midi_workflow_is_repeatable():
    original=source()
    first=conductor(original)
    after1=parse_smf(stage_result(original,first).binary)
    second=automation(after1)
    after2=parse_smf(stage_result(after1,second).binary)
    third=take(after2)
    after3=parse_smf(stage_result(after2,third).binary)
    fourth=clip_step(after3,clip_from(original))
    plan=MidiTransactionPlan(original.sha256,(first,second,third,fourth))
    raw=encode_transaction_plan(plan)
    assert decode_transaction_plan(raw)==plan
    a=run_midi_transaction(original,plan)
    b=run_midi_transaction(original,plan)
    assert a.binary==b.binary and a.receipt.as_dict()==b.receipt.as_dict()
    assert len(a.receipt.stages)==4
    assert {s.kind for s in a.receipt.stages}=={'conductor','automation','take','clip_paste'}
    assert len([e for e in a.midi.events if e.is_note_on])==3
    assert encode_smf(original.midi)==encode_smf(source().midi)


def test_stale_input_source_fails_before_modifications():
    base=source()
    first=conductor(base)
    stale_source=source((e(20,0x9,0,60,80),e(120,0x8,0,60,0)))
    with pytest.raises(MidiIntegrityError):
        run_midi_transaction(stale_source,MidiTransactionPlan(base.sha256,(first,)))


def test_stale_later_stage_fails_without_partial_artifacts():
    base=source()
    first=conductor(base)
    second=TransactionStep('wrong','automation','a'*64,
                           automation(base).payload)
    plan=MidiTransactionPlan(base.sha256,(first,second))
    original=encode_smf(base.midi)
    with pytest.raises(MidiIntegrityError,match='stage source'):
        run_midi_transaction(base,plan)
    assert encode_smf(base.midi)==original


def test_expected_output_sha_is_an_atomic_guard():
    base=source()
    first=replace(conductor(base),expected_output_sha256='f'*64)
    with pytest.raises(MidiIntegrityError,match='stage pin'):
        run_midi_transaction(base,MidiTransactionPlan(base.sha256,(first,)))


def test_final_result_pin_is_checked():
    base=source()
    first=conductor(base)
    plan=MidiTransactionPlan(base.sha256,(first,),expected_result_sha256='f'*64)
    with pytest.raises(MidiIntegrityError,match='final output'):
        run_midi_transaction(base,plan)


def test_transaction_receipt_chains_preserved_provenance():
    base=source()
    first=conductor(base)
    result=stage_result(base,first)
    receipt=result.receipt.as_dict()
    assert receipt['original_source_sha256']==base.sha256
    assert receipt['transaction_plan_sha256']==MidiTransactionPlan(base.sha256,(first,)).sha256
    assert receipt['stages'][0]['action_sha256']==first.sha256
    assert receipt['intermediate_file_artifacts_published'] is False


def test_duplicate_action_labels_rejected():
    base=source()
    first=conductor(base)
    with pytest.raises(MidiFormatError,match='unique'):
        MidiTransactionPlan(base.sha256,(first,first))


def test_noncanonical_json_rejected():
    base=source()
    plan=MidiTransactionPlan(base.sha256,(conductor(base),))
    raw=encode_transaction_plan(plan)
    with pytest.raises(MidiFormatError):
        decode_transaction_plan(raw.replace(b'"protocol":',b' "protocol":'))


def test_unknown_schema_field_rejected():
    base=source()
    row=MidiTransactionPlan(base.sha256,(conductor(base),)).as_dict()
    row['dangerous_path']='../../temp'
    with pytest.raises(MidiFormatError):
        decode_transaction_plan(json.dumps(row).encode(),require_canonical=False)


def test_nonhex_payload_rejected_before_decode():
    base=source()
    row=MidiTransactionPlan(base.sha256,(conductor(base),)).as_dict()
    row['steps'][0]['payload_hex']='abcg'
    with pytest.raises(MidiFormatError):
        decode_transaction_plan(json.dumps(row).encode(),require_canonical=False)


def test_transaction_rejects_unknown_stage_type():
    base=source()
    with pytest.raises(MidiWorkstationError,match='Unknown'):
        replace(conductor(base),kind='execute_python')


def test_clip_paste_step_needs_explicit_placement():
    base=source()
    clip=clip_from(base)
    with pytest.raises(MidiWorkstationError):
        TransactionStep('region','clip_paste',base.sha256,encode_region(clip))


def test_clip_paste_step_disallows_stale_placement_pin():
    base=source()
    clip=clip_from(base)
    from dataclasses import asdict
    opts=MidiRegionPasteOptions('f'*64,0,0,200)
    with pytest.raises(MidiIntegrityError):
        TransactionStep('paste','clip_paste',base.sha256,encode_region(clip),placement=asdict(opts))


def test_duplicate_lowercase_and_uppercase_labels_distinct():
    base=source()
    first=conductor(base)
    second=replace(first,label='Tempo')
    with pytest.raises(MidiFormatError):
        MidiTransactionPlan(base.sha256,(first,first))
    assert first.sha256!=second.sha256


def test_seventeen_steps_refused_before_parse():
    base=source()
    steps=tuple(replace(conductor(base),label=f'step{i}') for i in range(17))
    with pytest.raises(MidiWorkstationError):
        MidiTransactionPlan(base.sha256,steps)


@pytest.mark.parametrize('bad', ['', '../file', 'with space','_bad','Ä','a'*70])
def test_invalid_stage_labels_rejected(bad):
    base=source()
    with pytest.raises(MidiWorkstationError):
        replace(conductor(base),label=bad)


def test_replay_source_is_unmodified_after_success():
    base=source()
    before=encode_smf(base.midi)
    stage_result(base,conductor(base))
    assert before==encode_smf(base.midi)


def test_repeated_same_inputs_have_same_receipt_and_bytes():
    base=source()
    stage=conductor(base)
    outputs=[stage_result(base,stage) for i in range(20)]
    assert len({x.receipt.output_sha256 for x in outputs})==1
    assert len({encode_transaction_plan(MidiTransactionPlan(base.sha256,(stage,))) for x in outputs})==1
