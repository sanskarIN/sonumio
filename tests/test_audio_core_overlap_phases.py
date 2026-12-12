"""Fully covered phase oracles for overlap-add diagnostics."""
import math

import numpy as np
import pytest

from sonumio.audio_core import overlap_envelope, validate_cola


def test_cola_counts_every_overlapping_window_shift():
    # Eight constant windows overlap at every phase once fully primed.
    window = np.ones(32)
    assert validate_cola(window, 4)
    np.testing.assert_array_equal(overlap_envelope(window, 4), np.full(12, 8.0))


def test_cola_detects_an_imbalance_in_a_late_window_tap():
    # The old warm-up slice never saw the additional tap in phase 3.
    window = np.zeros(32)
    window[:4] = 1
    window[31] = 0.5
    assert not validate_cola(window, 4)
    assert not validate_cola(window, 4, square=True)


@pytest.mark.parametrize("square", [False, True])
@pytest.mark.parametrize("periods", [3, 4, 6, 20])
def test_overlap_envelope_matches_oracle_for_strided_window_with_partial_tail(
    square, periods,
):
    window = (np.arange(50, dtype=np.float32) - 20)[::2]
    hop = 7
    phase_sums = [
        math.fsum(
            float(window[i]) ** (2 if square else 1)
            for i in range(phase, len(window), hop)
        )
        for phase in range(hop)
    ]
    expected = phase_sums * max(1, periods - 3)
    np.testing.assert_array_equal(
        overlap_envelope(window, hop, periods=periods, square=square), expected,
    )
