# Stateful pulse-width oscillator

The procedural oscillator in `synthesis.py` remains unchanged: it provides
one-shot anti-aliased saw, triangle, square and fixed-duty pulse. The
`PulseWidthOscillator` is a separate standard-library control for generating a
pulse with **moving** duty and continuous phase across offline blocks. It is
not selected automatically by any score, CLI, or polyphonic voice.

```python
from sonumio.audio_core.pulse_width_oscillator import PulseState, PulseWidthOscillator

osc = PulseWidthOscillator(48000, state=PulseState(phase=0.0, duty=0.5))
opening = osc.render(2048, frequency_hz=330., duty_target=0.35)
# Keep the next-sample state with the sample cursor if restoring later.
osc = PulseWidthOscillator(48000, state=osc.state)
continuation = osc.render(2048, frequency_hz=330., duty_target=0.70)
```

* The sample rate is 8,000–384,000 Hz, frequency is 1 Hz–0.30 times
  sample rate, and duty is 2–98% of one cycle. Scalars apply throughout a
  block; sequence arguments supply one value per frame. Blocks are at most
  16,384 double samples (128 KiB in the result on conventional 64-bit
  Python platforms). Mutable input sequences must stay unchanged during
  a call. Rejected blocks leave the next-sample state unchanged.
* Phase and smoothed duty are carried separately. The sample uses the
  current phase and duty; duty follows its target by no more than half the
  current phase increment when advancing to the next frame. Identical
  sequenced controls produce identical samples and state across block cuts
  within one Python/platform, including single-frame blocks. This slew
  makes the moving edge always advance at between half and 1.5 times the
  cycle increment and keeps both edges below half the sample rate.
* Two quadratic PolyBLEP-corrected saws provide rising/falling edges with
  their respective instantaneous widths, rather than thresholding an
  aliased pulse. The half-difference removes the ideal static pulse's
  cycle mean and preserves headroom without a post-render clamp. Away
  from an edge the plateaus are `1 − duty` and `−duty`. The actual mean
  during modulation is not promised to be zero.
* This is an approximate, inexpensive alias-reduction method, not an
  ideal band-limit, particularly during abrupt pitch or pulse-width changes.
  It makes no real-time performance or perceptual claim. Coherent-bin
  tests compare static out-of-harmonic energy against an uncorrected pulse.
