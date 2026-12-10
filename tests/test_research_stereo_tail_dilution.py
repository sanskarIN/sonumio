"""Document that one extra window cannot guarantee local tail detection."""
from __future__ import annotations

import pytest
from research.tail_phase_flip_study import analyze


@pytest.mark.parametrize('duration',[1,10,120])
def test_late_polarity_reversal_is_analyzed_but_time_averaged(duration):
    entry=analyze((duration,))['results'][0]
    before=entry['legacy']
    after=entry['padded']
    assert entry['final_512_frame_equal_mix_rms']==0
    assert after['windows']==before['windows']+1
    assert after['partial_window_added'] is True
    assert before['partial_window_added'] is False
    assert 0<=after['band_500_2000_mono_retention']<=1
    assert after['band_500_2000_mono_retention'] < before[
        'band_500_2000_mono_retention']
    if duration==120:
        # Long-form integrated measures remain nearly 1 despite a fully
        # cancelling final 512-frame region; don't promise tail detection.
        assert after['band_500_2000_mono_retention']>.999
        assert abs(entry['mono_retention_delta'])<.001
    if duration==1:
        assert abs(entry['mono_retention_delta'])>.001


def test_invalid_duration_fails_without_source():
    with pytest.raises(ValueError):
        analyze((121,))
