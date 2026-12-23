# Optional FM operator envelope

The polyphonic engine already produces two-operator phase-modulation (FM) voices.
A fixed-index timbre, including the stock fm_keys preset, stays on its original
Fourier synthesis path. A custom timbre can give its modulator an independent
sample-clock ADSHR shape; the carrier still uses the ordinary amplitude ADSR.

~~~python
from dataclasses import replace
from sonumio.audio_core.polyphonic_fm_envelope import FMEnvelope
from sonumio.audio_core.polyphonic_synthesis import Note, PRESETS, PolyphonicRenderer

timbre = replace(PRESETS["fm_keys"], operator_envelope=FMEnvelope(floor=.15))
renderer = PolyphonicRenderer(
    [Note("swelling-fm", 0, 12000, 53, 110, "fm_keys")],
    timbres={"fm_keys": timbre},
)
for samples in renderer.blocks(512):
    pass  # consume the stereo block
~~~

At level y, the index in radians is:

~~~
velocity-adjusted index * (floor + (1 - floor) * y)
~~~

The attack starts at floor. At key-up, release starts at the current operator
level even if the note ends partway through the attack, hold or decay. At
release end the index settles at floor. The operator does not add any output
tail: the carrier's ADSR and voice-steal fade still own the note lifetime.
Repeated pitches are separate voices, with separate note ages and releases.
An index of zero or a floor of one takes the original fixed-index path.

The operator shape reuses EnvelopeSpec but requires smooth attack, decay and
release of at least 10 ms. A shorter ramp or unsupported curve fails before
rendering. The operator's scheduled gate and release must fit the existing
120-second clock. The default shape is 25 ms attack, 20 ms hold, 130 ms decay,
40% sustain and 100 ms release.

The renderer interpolates a shared immutable 2049 × 25 table at 1/256 radian
spacing for indices from 0 through 8. Each row uses the same normalization as
fixed-index FM. Its two-sided absolute coefficient sum is at most one; convex
interpolation, pruning and sideband tapering preserve that bound within float
roundoff. Only one block's interpolation vectors are allocated. Configuring
more live bands costs additional bounded per-frame work; very large scores can
be rejected by the existing work budget. DC bands are deliberately omitted.

The oscillators retain the existing signed frequency reflection, oscillator
phase path, pitch controls and output taper, with extra margin for index
motion. Modulating the index adds transient bandwidth; this is not a claim
that every transient is strictly alias-free. This is an offline two-operator
model, not a general FM algorithm graph or a realtime guarantee. This opt-in
is also available in custom JSON score timbres; see
[score envelope controls](POLYPHONIC_SCORE_ENVELOPES.md). Stock presets
and the MIDI CLI maintain their existing behavior.
