"""Compare new stereo release metrics with a separately implemented array oracle."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import math
import pytest

from sonumio.audio_core.stereo_delivery import StereoNumericalSummary
from sonumio.audio_core.stereo_compare import stereo_comparison_metrics


ORACLE=Path(__file__).resolve().parents[1]/'research'/'stereo_release_sensitivity.py'
spec=importlib.util.spec_from_file_location('stereo_release_sensitivity',ORACLE)
mod=importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)


def to_summary(record):
    return StereoNumericalSummary(**record)


def test_oracle_json_is_deterministic_under_seed():
    a=mod.canonical_json_bytes(mod.measurements())
    b=mod.canonical_json_bytes(mod.measurements())
    assert a==b
    assert b'"protocol":"sonumio-stereo-release-numeric-study-v1"' in a


def test_oracle_has_expected_distinct_release_conditions():
    cases={entry['name']:entry for entry in mod.measurements()['cases']}
    assert len(cases)==11
    assert cases['identity']['signed_change']['correlation_change']==0
    assert cases['polarity_inverse']['signed_change']['correlation_drop']>1.5
    assert cases['right_gain_half']['signed_change']['lr_balance_shift_db'] < -5
    assert cases['right_gain_double']['signed_change']['lr_balance_shift_db'] > 3
    assert cases['uniform_gain_half']['signed_change']['lr_balance_shift_db']==pytest.approx(0,abs=1e-5)
    assert cases['added_dc']['signed_change']['channel_dc_difference_increase']>0
    assert cases['both_mute']['signed_change']['correlation_change'] is None


def test_oracle_matches_release_comparison_arithmetic():
    result=mod.measurements()
    before=to_summary(result['before'])
    for case in result['cases']:
        after=to_summary(case['after'])
        actual=stereo_comparison_metrics(before,after,
            reference_frames=result['frames'],candidate_frames=result['frames'])
        for key,expected in case['signed_change'].items():
            observed=getattr(actual,key)
            if expected is None:
                assert observed is None,(case['name'],key)
            else:
                assert observed==pytest.approx(expected,abs=1e-8),(case['name'],key)


@pytest.mark.parametrize('name',[ 'centered_correlation','equal_mix_retention',
                                  'left_rms','right_rms','minimum_channel_rms'])
def test_oracle_values_are_in_declared_bounds(name):
    info=mod.measurements()['before']
    assert math.isfinite(info[name])
    assert info[name]>=(-1 if name=='centered_correlation' else 0)


def test_oracle_independent_of_pcm_packetization():
    # Its direct-array formulas are the scalar reference for the production
    # packet-invariant channel relationship meter, not a replacement for it.
    before,scenarios=mod.synthetic_scenarios()
    reference=mod.reference_stereo_metrics(before)
    assert mod.reference_stereo_metrics(before.copy())==reference
    assert mod.reference_stereo_metrics(scenarios['identity'])==reference
