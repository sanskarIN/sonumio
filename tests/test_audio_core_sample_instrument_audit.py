"""Independent cell, signal and loop references for bank-level audit policies."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError, AudioLimitError
from sonumio.audio_core.sample_instrument_audit import (BankAuditLimits, BankAuditPolicy, BankAuditRule, CoverageDomain,
    audit_bank, parse_bank_audit, preflight_bank_audit)
from sonumio.audio_core.sample_instrument_library import BankSelection
from sonumio.audio_core.sample_instrument_model import InstrumentBank, InstrumentProgram, InstrumentZone, SampleLoop
from sonumio.audio_core.sample_sequence import SequenceError
from test_audio_core_sample_instrument_condition import fixture


def setup(*,zones=None,samples=None,rate=8000,bend=200.):
    b=fixture(samples,rate=rate);p=b.bank.programs[0]
    p=replace(p,zones=zones or p.zones,bend_range_cents=bend)
    return BankSelection(InstrumentBank(b.bank.assets,(p,)),b.sources)


def policy(b,domain=CoverageDomain(60,60),limits=BankAuditLimits(),rate=8000):
    return BankAuditPolicy(b.digest,rate,(BankAuditRule('patch',domain,limits),))


def test_coverage_exact_cells_against_brute_force():
    zones=(InstrumentZone('a','src',0,32,60,58,62,10,80),
        InstrumentZone('b','src',0,32,60,60,64,30,100,alternate_group='rr'),
        InstrumentZone('c','src',0,32,60,60,64,70,127,alternate_group='rr'))
    b=setup(zones=zones);domain=CoverageDomain(56,65,1,127)
    result=audit_bank(b,policy(b,domain),include_spans=True).programs[0].coverage
    matches=[];layers=[]
    for k in range(56,66):
        for v in range(1,128):
            selected=[z for z in zones if z.matches(k,v)]
            matches.append(len(selected));layers.append(sum(z.alternate_group is None for z in selected)+len({z.alternate_group for z in selected if z.alternate_group}))
    assert result.covered_cells==sum(x>0 for x in matches)
    assert result.peak_layers==max(layers)
    assert result.alternate_cells==sum(a>b for a,b in zip(matches,layers))
    expanded=[(r.matches,r.sounding_layers) for r in result.spans for _ in range(r.velocity_low,r.velocity_high+1)]
    assert expanded==list(zip(matches,layers))


def test_nominal_and_bend_risk_distinguished_and_any_alternate_counts():
    # At key 95, a sinc voice ratio is just below 8; positive bend exceeds 8.
    z=InstrumentZone('z','src',0,32,60,94,97,interpolation='sinc16',alternate_group='rr')
    a=replace(z,name='safe',root_note=95)
    b=setup(zones=(z,a));p=policy(b,CoverageDomain(94,97,1,10))
    report=audit_bank(b,p,include_spans=True);coverage=report.programs[0].coverage
    expected_nominal=expected_bend=0
    for key in range(94,98):
        r=2**((key-60)/12)
        expected_nominal+=10*(r>8)
        expected_bend+=10*(r*2**(200/1200)>8)
    assert (coverage.unsafe_nominal_cells,coverage.unsafe_bend_cells)==(expected_nominal,expected_bend)
    assert coverage.peak_layers==1 and coverage.alternate_cells==40 and not report.passed
    assert coverage.unfiltered_downsampling_cells==0


def test_unfiltered_risk_and_release_trigger_scope():
    a=InstrumentZone('a','src',0,32,60,60,61)
    r=replace(a,name='r',trigger='release',root_note=72)
    b=setup(zones=(a,r));rule=BankAuditRule('patch',CoverageDomain(60,61,1,10),BankAuditLimits(maximum_unfiltered_downsampling=0))
    release=BankAuditRule('patch',CoverageDomain(60,61,1,10,'release'),BankAuditLimits(maximum_unfiltered_downsampling=0))
    report=audit_bank(b,BankAuditPolicy(b.digest,8000,(rule,release)))
    assert not report.programs[0].passed and report.programs[1].passed
    assert report.programs[0].coverage.unfiltered_downsampling_cells==20
    assert report.programs[1].coverage.unfiltered_downsampling_cells==0
    assert len(report.programs[0].zones)==len(report.programs[1].zones)==1


def test_region_signal_matches_numpy_and_policy_findings():
    x=np.array([0,0,.2,.4,1.2,-.2],np.float32);samples=np.stack((x,-x))
    z=InstrumentZone('a','src',1,6,60,60,60)
    b=setup(samples=samples,zones=(z,),bend=0)
    report=audit_bank(b,policy(b,limits=BankAuditLimits(maximum_zone_dc=.1,minimum_zone_rms=.9)))
    row=report.programs[0].zones[0];values=samples[:,1:].astype(np.float64)
    assert row.signal.rms==pytest.approx(np.sqrt(np.mean(values**2)))
    assert row.signal.peak==np.max(np.abs(values)) and row.signal.overrange_samples==2
    assert row.signal.centered_stereo_correlation==pytest.approx(-1.) and row.signal.exact_zero_frames==1
    assert {f.metric for f in report.programs[0].findings}=={'zone_peak','zone_rms','zone_abs_dc'}


def test_loop_audit_wrap_and_pingpong_turns():
    samples=np.arange(32,dtype=np.float32)/32
    a=InstrumentZone('a','src',0,32,loop=SampleLoop(4,12))
    b=replace(a,name='b',loop=SampleLoop(4,12,'pingpong'))
    c=replace(a,name='c',loop=SampleLoop(4,12,crossfade=2))
    bank=setup(samples=samples,zones=(a,b,c))
    rows=audit_bank(bank,policy(bank)).programs[0].zones
    forward,ping,cross=(z.loop for z in rows)
    assert forward.effective_period_frames==8 and forward.maximum_step==7/32
    assert ping.effective_period_frames==14 and ping.maximum_step==1/32 and ping.maximum_slope_change==2/32
    assert cross.effective_period_frames==6
    last=(samples[11]+samples[5])/2
    assert cross.maximum_step==abs(last-samples[6])


def test_alternate_level_policy_only_overlapping_candidates():
    a=InstrumentZone('a','src',0,32,60,60,60,1,90,gain=.5,alternate_group='rr')
    b=replace(a,name='b',gain=1.,velocity_low=60)
    c=replace(a,name='c',gain=0.,velocity_low=91,velocity_high=127)
    bank=setup(zones=(a,b,c))
    report=audit_bank(bank,policy(bank,limits=BankAuditLimits(maximum_alternate_level_spread_db=3))).programs[0]
    assert len(report.alternates)==1 and report.alternates[0].zones==('a','b')
    assert report.alternates[0].spread_db==pytest.approx(20*math.log10(2))
    assert report.findings[0].metric=='alternate_level_spread_db'
    silent=setup(zones=(a,replace(b,gain=0.)))
    report=audit_bank(silent,policy(silent,limits=BankAuditLimits(maximum_alternate_level_spread_db=120))).programs[0]
    assert report.alternates[0].mixed_silence and report.alternates[0].spread_db is None
    assert any(f.observed is None for f in report.findings)


def test_unique_source_scan_preflight_and_resource_guard(monkeypatch):
    from sonumio.audio_core import sample_instrument_audit as module
    zone=InstrumentZone('a','src',0,32);b=setup(zones=(zone,replace(zone,name='b')));p=policy(b)
    prep=preflight_bank_audit(b,p)
    assert prep.unique_regions==1 and prep.eligible_zones==2 and prep.sample_work==32
    original=module._signal;calls=[]
    def spy(*args):calls.append(1);return original(*args)
    monkeypatch.setattr(module,'_signal',spy);audit_bank(b,p);assert len(calls)==1
    monkeypatch.setattr(module,'MAX_AUDIT_SAMPLES',1)
    with pytest.raises(AudioLimitError):audit_bank(b,p)
    assert len(calls)==1


def test_empty_domain_coverage_and_details_guard():
    b=setup(zones=(InstrumentZone('a','src',0,32,60,0,40),));p=policy(b)
    report=audit_bank(b,p)
    assert not report.passed and report.programs[0].coverage.covered_cells==0
    assert report.summary()['findings']==1
    assert report.summary(details=1)['programs'][0]['findings'][0]['metric']=='covered_cells'
    with pytest.raises(SequenceError):report.summary(details=5000)


def test_policy_roundtrip_and_strict_schema():
    b=setup();p=policy(b);assert parse_bank_audit(p.encode())==p
    with pytest.raises(AudioIntegrityError):audit_bank(b,replace(p,bank_sha256='0'*64))
    raw=json.loads(p.encode());raw['rules'][0]['limits']['anything']=0
    with pytest.raises(SequenceError):parse_bank_audit(json.dumps(raw).encode())
    with pytest.raises(SequenceError):BankAuditPolicy(b.digest,8000,(p.rules[0],p.rules[0]))
