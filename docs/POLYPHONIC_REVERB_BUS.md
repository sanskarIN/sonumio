# Procedural score reverb bus

Optional stereo post-mix reverb for JSON score files only. It is separate
from the sample-mixer FDN room effect, which is unchanged. MIDI does not
gain a reverb switch. Existing scores without the field keep their exact
renderer, byte output and reports. A validated zero-wet bus with omitted
or zero tail_frames also uses the unchanged renderer and reports.

Use the existing synthesize command:

    sonumio-instrument synthesize examples/polyphonic_reverb_bus.json --output echo-step.wav

The example is an original six-note stereo phrase. Its numeric fields are
a reproducible fixture, not a calibrated room preset.

## Schema

The optional top-level reverb_bus object accepts wet, rt60_seconds,
damping, diffusion, stereo_spread_seconds, comb_delays_seconds,
diffuser_delays_seconds, and tail_frames. Delay lists use seconds, with
one to eight combs and zero to four diffusers. Rate and channel topology
come from score settings, not from the bus. With positive wet, a stereo
score with notes and an explicit positive tail_frames value is required.
All controls share the standalone reverb's validated ranges. Unknown
fields, wrong JSON types and ambiguous simultaneous active delay_bus and
reverb_bus are errors. Either can be explicitly bypassed; this does not
establish a cascade order or silently switch off a configured wet effect.

## Timing, headroom and export

The dry voice renderer's existing length already includes each note's
release (and any explicitly specified dry duration). The reverb adds
exactly the requested silence in output frames, at most eight seconds,
within the existing 120-second combined geometry cap. In addition to the
unchanged voice work limit, the bus independently caps the number of
channel-frames times stateful stages at 48,000,000. Neither bound is a
performance or real-time assertion.

The dry and wet paths use static gain bounds, not a peak limiter or
post-render normalization. Last-frame finalization requires the standalone
state-derived future peak bound to be at most 0.0001 (-80 dBFS); otherwise
the tail cannot be safely omitted and the export fails. Increase the fixed
tail budget within the score limits or reduce RT60; the renderer never
extends, clips or silently drops a configured tail. The existing WAV
export publishes atomically only after geometry and output/hash checks.
A failed renderer cannot be reused. Previously read blocks from a caller's
direct iterator are not rollbackable; use the offline exporter for a
single all-or-nothing file.

The installed command reports the dry and tail frame counts, tail bound
and limit, state storage and wet mix under post_mix_reverb on successful
wet renders. Metered samples/peak/RMS describe post-mix output, while
voice counters and mix_gain remain the underlying scheduler and dry mixer
values. The result remains mono/stereo PCM24-capable as before; this
effect cannot be activated on mono, does not introduce a new audio format,
and is not evidence of independent listening or sample authenticity.
