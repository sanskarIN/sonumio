"""Stdlib controls for static edge spectra and automated pulse continuity."""
from array import array
import math
import random
import unittest

from sonumio.audio_core.pulse_width_oscillator import (
    MAX_BLOCK_FRAMES, PulseState, PulseWidthOscillator,
)


class PulseWidthTests(unittest.TestCase):
    def test_controls_and_state_resume_are_bit_identical_at_block_boundaries(self):
        rng = random.Random(1805)
        freqs = [rng.uniform(1, 14400) for _ in range(103)]
        duty = [rng.choice((.02, .98, .5, .32)) for _ in freqs]
        initial = PulseState(.991, .33)
        whole = PulseWidthOscillator(48000, state=initial)
        expected = whole.render(len(freqs), freqs, duty)
        for sizes in ((103,), (7, 0, 11, 1, 84), (1,) * 103):
            worker = PulseWidthOscillator(48000, state=initial)
            actual = array("d")
            start = 0
            for count in sizes:
                stop = start + count
                actual.extend(worker.render(count, freqs[start:stop], duty[start:stop]))
                worker = PulseWidthOscillator(48000, state=worker.state)
                start = stop
            self.assertEqual(actual.tobytes(), expected.tobytes())
            self.assertEqual(worker.state, whole.state)

    def test_scalar_and_vector_controls_have_identical_bytes(self):
        initial = PulseState(.2, .98)
        a = PulseWidthOscillator(48000, state=initial)
        b = PulseWidthOscillator(48000, state=initial)
        self.assertEqual(a.render(47, 1500, .02).tobytes(),
                         b.render(47, [1500] * 47, [.02] * 47).tobytes())
        self.assertEqual(a.state, b.state)

    def test_duty_slew_keeps_forward_moving_edge_and_reaches_target(self):
        osc = PulseWidthOscillator(48000, state=PulseState(.9375, .5))
        # Binary-exact step (1/16 cycle) and limit (1/32).
        osc.render(1, 3000, .75)
        self.assertEqual(osc.state, PulseState(0, .53125))
        osc.render(7, 3000, .75)
        self.assertEqual(osc.state, PulseState(.4375, .75))
        osc.render(3, 3000, .25)
        self.assertEqual(osc.state, PulseState(.625, .65625))
        osc.render(40, 3000, .26)
        self.assertEqual(osc.state.duty, .26)
        osc.render(1, 3000, .25)
        self.assertEqual(osc.state.duty, .25)

    def test_independent_plateau_and_edge_zero_phase_oracle(self):
        # At fixed 25% duty, comparison with the centered ideal pulse far
        # from either edge is exact. At a rising edge the signal is the
        # midpoint between neighboring plateaus, rather than a jump.
        for phase, expected in ((.125, .75), (.5, -.25), (0., .25), (.25, .25)):
            worker = PulseWidthOscillator(48000, state=PulseState(phase, .25))
            self.assertEqual(worker.render(1, 100, .25)[0], expected)

    def test_coherent_static_bins_show_lower_out_of_harmonic_alias_energy(self):
        # Integer FFT bins (direct DFT here) eliminate leakage. Ignore only
        # the legal harmonics of the fundamental, and measure their complement.
        n = 128
        for fundamental, duty in ((19, .31), (29, .50), (37, .02), (23, .98)):
            with self.subTest(fundamental=fundamental, duty=duty):
                osc = PulseWidthOscillator(48000, state=PulseState(0., duty))
                actual = osc.render(n, 48000 * fundamental / n, duty)
                naive = [float((j * fundamental % n) / n < duty) - duty for j in range(n)]
                def power(samples, bin_index):
                    angle = math.tau * bin_index / n
                    s = math.fsum(x * math.sin(angle * i) for i, x in enumerate(samples))
                    c = math.fsum(x * math.cos(angle * i) for i, x in enumerate(samples))
                    return s * s + c * c

                alias = [k for k in range(1, n // 2 + 1)
                         if k == n // 2 or k % fundamental != 0]
                self.assertLess(sum(power(actual, k) for k in alias),
                                .025 * sum(power(naive, k) for k in alias))
                # Reject a silent/near-silent "antialias" implementation.
                self.assertGreater(power(actual, fundamental),
                                   .20 * power(naive, fundamental))

    def test_extreme_moving_controls_are_bounded_without_post_clip(self):
        rng = random.Random(7)
        for sample_rate in (8000, 48000, 384000):
            osc = PulseWidthOscillator(sample_rate, state=PulseState(.99999, .02))
            freqs = [rng.choice((1., sample_rate * .30)) for _ in range(188)]
            duties = [rng.choice((.02, .98)) for _ in freqs]
            samples = osc.render(len(freqs), freqs, duties)
            self.assertTrue(all(math.isfinite(x) and -1 <= x <= 1 for x in samples))
            self.assertGreater(max(samples) - min(samples), .30)
            self.assertTrue(0 <= osc.state.phase < 1)
            self.assertTrue(.02 <= osc.state.duty <= .98)

    def test_a_rejected_block_keeps_state_even_after_valid_prefix(self):
        osc = PulseWidthOscillator(48000, state=PulseState(.9375, .5))
        initial = osc.state
        for n, freq, duty in ((3, [100, 100, float("nan")], .25),
                              (3, 100, [.25, .25, float("inf")]),
                              (2, 100, [.25]), (1, 15000, .45), (1, True, .3),
                              (1, 1, "0"), (1, 1, .99),
                              (MAX_BLOCK_FRAMES + 1, 1, .5), (True, 1, .5),
                              (1, 10 ** 1000, .5)):
            with self.subTest(n=n, freq=type(freq), duty=type(duty)):
                with self.assertRaises(ValueError):
                    osc.render(n, freq, duty)
                self.assertEqual(osc.state, initial)

    def test_empty_block_and_constructor_validation(self):
        osc = PulseWidthOscillator(48000)
        state = osc.state
        self.assertEqual(osc.render(0, [], []), array("d"))
        self.assertIs(osc.state, state)
        for sample_rate in (True, 0, 7999, 384001, 48000.0):
            with self.assertRaises(ValueError):
                PulseWidthOscillator(sample_rate)
        for phase, duty in ((1.0, .5), (float("-inf"), .5), (False, .5), (.2, .01)):
            with self.assertRaises(ValueError):
                PulseState(phase, duty)
