from dataclasses import replace
import json

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_mix_freeze import FreezeSelection, create_freeze, verify_freeze
from sonumio.audio_core.sample_mix_freeze_compare import (FrozenPair, FreezeComparePlan,
    parse_freeze_compare, compare_frozen_mixes)
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.sample_sequence_preview import FrameRegion
from test_audio_core_sample_mix_archive import fixture


def frozen(gain=None,region=FrameRegion(0,13)):
    b,r=fixture()
    if gain is not None:
        master=replace(r.graph.nodes[-1],gain=gain)
        r=replace(r,graph=replace(r.graph,nodes=(*r.graph.nodes[:-1],master)))
    r=replace(r,options=replace(r.options,region=region))
    return verify_freeze(create_freeze(b,r,(FreezeSelection('master'),FreezeSelection('node','a'))))


def test_exact_frozen_null_and_packet_invariance():
    a=frozen();b=frozen(region=FrameRegion(3,13))
    plan=FreezeComparePlan(a.archive_sha256,b.archive_sha256,(FrozenPair('m','master','master',3),FrozenPair('n','node','node',3)))
    assert parse_freeze_compare(plan.encode())==plan
    result=compare_frozen_mixes(a,b,plan,packet_frames=1)
    assert result.passed
    assert all(pair.bytes_equal and pair.delta.samples_equal for pair in result.pairs)
    assert result==compare_frozen_mixes(a,b,plan,packet_frames=7)
    assert result.pairs[0].before_project_region==result.pairs[0].after_project_region==FrameRegion(3,13)


def test_independent_numeric_delta_and_tolerance():
    a=frozen();b=frozen(gain=.75)
    pair=FrozenPair('m','master','master')
    plan=FreezeComparePlan(a.archive_sha256,b.archive_sha256,(pair,))
    result=compare_frozen_mixes(a,b,plan)
    assert not result.passed and not result.pairs[0].bytes_equal
    before=a.sources['master'].samples.astype(np.float64);after=b.sources['master'].samples.astype(np.float64)
    delta=after-before
    channel=result.pairs[0].delta.channels[0]
    assert channel.peak_delta==float(np.max(np.abs(delta)))
    assert channel.delta_rms==pytest.approx(float(np.sqrt(np.mean(delta**2))))
    assert channel.peak_delta_frame==int(np.argmax(np.abs(delta)))
    accepted=replace(pair,max_peak_delta=channel.peak_delta,max_rms_delta=channel.delta_rms)
    assert compare_frozen_mixes(a,b,replace(plan,pairs=(accepted,))).passed


def test_explicit_offsets_and_different_absolute_regions():
    a=frozen();b=frozen(region=FrameRegion(2,13))
    pair=FrozenPair('m','master','master',1,0,frames=4)
    plan=FreezeComparePlan(a.archive_sha256,b.archive_sha256,(pair,))
    r=compare_frozen_mixes(a,b,plan).pairs[0]
    assert r.before_project_region==FrameRegion(1,5)
    assert r.after_project_region==FrameRegion(2,6)
    assert not r.delta.samples_equal


@pytest.mark.parametrize('pair',[FrozenPair('m','missing','master'),FrozenPair('m','master','master',13,0,1),
    FrozenPair('m','master','master',frames=14),FrozenPair('m','master','master',1)])
def test_invalid_comparison_ranges(pair):
    a=frozen();plan=FreezeComparePlan(a.archive_sha256,a.archive_sha256,(pair,))
    with pytest.raises(SequenceError):
        compare_frozen_mixes(a,a,plan)


def test_digest_guard_and_duplicate_plan():
    a=frozen();pair=FrozenPair('m','master','master')
    with pytest.raises(SequenceError):
        FreezeComparePlan(a.archive_sha256,a.archive_sha256,(pair,pair))
    with pytest.raises(AudioIntegrityError):
        compare_frozen_mixes(a,a,FreezeComparePlan('0'*64,a.archive_sha256,(pair,)))


def test_strict_plan_fields():
    a=frozen();p=FreezeComparePlan(a.archive_sha256,a.archive_sha256,(FrozenPair('m','master','master'),))
    obj=json.loads(p.encode());obj['pairs'][0]['extra']=True
    with pytest.raises(SequenceError):
        parse_freeze_compare(json.dumps(obj).encode())
