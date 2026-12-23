# Procedural polyphonic rendering

The DSP renderer is offline, deterministic for a fixed runtime, and does not
run a music-generation model. It renders independent envelope and modulation
state for up to 64 simultaneous voices. It provides the original four additive
timbres (keys, pluck, pad, sine) plus `fm_keys`, the inharmonic `bell`,
`sub_bass`, and the feedback-delay `string`.
These are synthesized sounds, not high-fidelity acoustic instrument models.

## Render a score

Use the `sonumio-instrument synthesize` subcommand with a
`sonumio-polyphonic-score-v1` JSON file. Note start/stop are absolute sample
frames; stop is exclusive and a release tail follows it. Pitch and expression
curves are relative to the note attack. Master gain is explicit and fixed by
default; rendering fails instead of clipping. Verify the exact output using
the optional `--expected-output-sha256` flag rather than assuming Windows/Linux
floating-point identity. See [voice envelopes in JSON scores](POLYPHONIC_SCORE_ENVELOPES.md)
for opt-in additive ADSHR and the independent FM modulation-index envelope.

## Render Standard MIDI notes and sustain

```powershell
sonumio-instrument synthesize-midi score.mid --instrument pluck --sample-rate 48000 --polyphony 16 --output review.wav
```

The existing bounded decoder handles format 0/1 PPQ. Tempo and note velocity
are honored. Exact cumulative tick-microseconds are computed at tempo changes;
each note boundary is rounded once to the nearest output frame (half up).
The CLI requires one explicit preset for all notes: `keys`, `pluck`,
`pad`, `sine`, `fm_keys`, `bell`, `sub_bass`, or `string`.
The additive `pluck` and the physical `string` are distinct presets.
Selecting one of the latter four names opts in to the newer models;
there is no default preset, program mapping, or custom timbre import.
The MIDI defaults are 48 kHz, stereo, 16 active voices, and 4,096 frames
per render block. The example spells out the rate and polyphony.

CC64 acts as a binary sustain pedal per MIDI channel (0–63 released,
64–127 pressed). While the
pedal is down, a physical key release leaves the note held; pedal-up starts
its normal synth envelope release. A new physical strike of the same key
after key-up makes a new voice. Existing stealing and tail limits still
apply, and pedal-up never resurrects a stolen voice.

At equal ticks, sustain and physical key-up events are evaluated in
ascending track number, then in wire order within a track. This does not
change the existing note-on ordering used for voice admission. In format 1,
tracks on the same channel share sustain
on the default port, but physical note-on/off pairing remains track-local.
A deferred note requires explicit pedal-up even at end-of-file; the renderer
does not invent a release or close an unpaired key. Half-pedal effects are not
modeled. Program changes, other controllers or performance messages, SysEx,
and channel-10 percussion remain unsupported. The separate sample-instrument
MIDI workflow is unchanged. This command is not a General MIDI player.

Output is mono or stereo signed PCM24 at 24, 44.1, 48, or 96 kHz. The RIFF data
chunk omits alignment padding from the PCM length and includes padding in the
enclosing RIFF length. Existing files are not replaced without explicit
overwrite; a failed requested digest leaves existing output untouched.

## Inharmonic modes and two-operator FM

`bell` uses independently damped, inharmonic resonant modes. `fm_keys`
uses a two-operator sine carrier/modulator with velocity-dependent index.
These are procedural approximations; neither is a sample of a real object.
The original four presets and score format remain supported unchanged.

Optional custom `timbres` entries can replace one of these named timbres. For
example, use this entry and set a note's `instrument` to `fm_keys`:

```json
{
  "fm_keys": {
    "model": "fm",
    "carrier_ratio": 1.0,
    "modulator_ratio": 2.0,
    "index": 2.4,
    "velocity_index": 0.85,
    "envelope": {"attack": 0.006, "decay": 0.35, "sustain": 0.42, "release": 0.23}
  }
}
```

FM ratios are 0.125–16 relative to the note's pitch, index is 0–8 radians,
and optional `carrier_phase` and `modulator_phase` are in cycles
(-1 to 1). The voice's effective index is
`index * (1 - velocity_index * (1 - velocity/127))`. An exact series
expansion truncated to orders −24 through +24 computes sidebands at
`carrier_ratio + n * modulator_ratio`; reflected bands retain their
correct sign and phase. DC is omitted. Each sideband participates in
the existing Nyquist taper before mixing. This is open-loop phase
modulation with a constant, velocity-derived index per note: there is no
operator feedback, arbitrary routing, or full anti-alias guarantee
for every continuously modulated score.

Use `"model": "spectrum"` with `envelope` and 1–48 `partials` to
define independent modes. Each partial requires a `ratio` (0.125–64)
and `amplitude` (-1 to 1), and optionally accepts `phase` (-1 to 1
cycles) and exponential `damping` (0–120 inverse seconds). Phase
wraps at each partial's frequency, not at the fundamental's cycle.
An omitted model still selects the original harmonic `amplitudes`
schema. Spectral damping and envelope release are independent.

Try the original synthesis example:

```sh
sonumio-instrument synthesize examples/polyphonic_fm_bell.json --output fm-bell.wav
```

## Subtractive low-pass voice

`sub_bass` uses a band-limited sawtooth and a causal resonant low-pass.
The same model can excite the filter with a square or triangle waveform.
It uses the wavetable engine's Fourier weights on the shared polyphonic
oscillator clock, so glides, vibrato and the existing high-frequency taper
apply before filtering. It does not generate a raw discontinuous wave
and try to remove already-aliased harmonics afterward.

Use `"model": "subtractive"` to replace a named timbre in a score:

```json
{
  "sub_bass": {
    "model": "subtractive",
    "waveform": "saw",
    "cutoff_hz": 180,
    "bright_cutoff_hz": 1700,
    "q": 0.92,
    "key_tracking": 0.28,
    "harmonics": 24,
    "envelope": {"attack": 0.006, "decay": 0.19, "sustain": 0.74, "release": 0.16},
    "filter_envelope": {"attack": 0.007, "decay": 0.16, "sustain": 0.23, "release": 0.12}
  }
}
```

Controls are Q 0.60–4, 1–32 Fourier harmonic slots, cutoffs 40–36,000 Hz
with the bright cutoff no lower than the main cutoff, and key tracking
0–1. Fixed per-note tracking scales each cutoff by
`(note_frequency / 440) ** key_tracking`; the resulting cutoffs
are limited to 40 Hz–42% of the sample rate. These settings change tone
without changing the pitch of the oscillator.

An optional filter envelope crossfades between two live,
independently stable RBJ low-pass outputs. It does not interpolate
feedback coefficients. Each note has its own float64 filter state;
stealing a note leaves that state live through its existing fade.
The amplitude envelope and stereo pan are applied after filtering.
A conservative impulse-response bound fixes the voice's allowable
gain before rendering, so resonance or an envelope change does not
silently normalize the mixed audio.

Dense workloads can batch the same per-sample recurrence horizontally
across independent filter stages using NumPy. The path activates only
with at least 96 live stages (for example, 48 voices with two filters)
and at least 64 contiguous frames. The source/output matrices use at most
2 MiB in slices of at most 512 frames; allocation refusal or smaller
groups keep the original scalar recurrence. No feedback operation is
moved across time or fused. The renderer is still offline and does not
claim real-time callback performance.

```sh
sonumio-instrument synthesize examples/polyphonic_subtractive_bass.json --output subtractive-bass.wav
```

### Stateful delay-line string

The `string` preset feeds a seeded, pick-position-shaped excitation through
the same damped Karplus–Strong feedback loop as the standalone plucked-string
reference. Unlike the `bell` partial bank (independent decaying sinusoids),
each delay sample here depends on previous displacement in the loop. Unlike
the existing additive `pluck`, this is a separate timbre, not a preset change.

Use `examples/polyphonic_physical_string.json` with the existing `synthesize`
command. An override with `"model":"plucked_string"` requires `envelope` and
accepts `damping` (per-loop multiplier .80–.99999), `brightness` (0–1),
`pluck_position` (.02–.48), and `excitation_smoothing` (1–15 samples).
The timeline owns note-off, release and stealing; the feedback ring keeps
moving during release and steal fades. It is initialized only for admitted
notes and reclaimed at their last frame. The 4–16,000-sample ring is bounded
by the active and tail polyphony caps (up to 16,384,000 bytes of live ring
storage at the maximum 64 active + 64 fading voices, before temporary
excitation or audio blocks). Admission charges both initialization and
feedback work.

Static key, concert A and bend are supported; a dynamic pitch curve or
nonzero vibrato is rejected for this fixed-delay timbre. Integer delay and
the brightness-filter phase cause approximate pitch, with larger
quantization toward shorter delays. Decay seconds also vary with pitch
because damping is per round trip. This models a simple decaying string,
not a calibrated instrument, fractional-delay model, or general
antialiasing result. Select this preset explicitly with `--instrument string`
for MIDI. Standalone plucked-string settings and existing presets are unchanged.

### Shared feedback delay

The optional top-level score field `"delay_bus": {"frames": 2880, "wet":
0.32, "feedback": 0.43}` adds one post-mix delay. Example:
`sonumio-instrument synthesize examples/polyphonic_delay_bus.json --output echo.wav`.
It uses the sequencer's existing stateful float64 delay, with separate
left/right histories (no crossfeed) and consecutive sample-clock blocks.
It is one master bus after voice envelopes, stealing, pan, and mix gain;
it is not a per-voice insert or a general routing graph. The MIDI CLI
does not expose a delay setting.

Frames specify the integer offset from one frame through one second.
Wet is a mix proportion from 0 to 1 and signed feedback is limited to
±0.95. For nonzero wet the dry and wet coefficients share a static scale
based on their worst-case amplitude sum, including the entire feedback
series. This reserves headroom without looking at peaks or limiting the
sound. Reported mix gain is the dry voice mix before the bus.

The score duration is the dry input span, including note releases.
The renderer adds silence to drive the feedback until any omitted wet
sample is bounded at or below -80 dBFS at unit input. Tail time is at least one
delay interval and at most eight seconds; configurations exceeding that
tail, the existing 120-second combined duration, or synthesis work limit
are rejected instead of truncating to fit. At most 1,536,000 bytes of
ring storage are used (96 kHz stereo). No effect is allocated and output
audio is unchanged when the field is absent or wet is 0. This is offline
processing, not a real-time performance claim.


## Opt-in voice modulation

A score note may provide a `modulation` array of at most four sine LFO
routes. For example, the two routes below add vibrato and tremolo to
one voice. See `examples/polyphonic_voice_modulation.json`.

```json
[
  {"target": "pitch", "frequency_hz": 5.5, "depth": 0.015,
   "phase_cycles": 0.25, "fade_in": 0.08},
  {"target": "gain", "frequency_hz": 3, "depth": 0.4, "fade_in": 0.03}
]
```

Rate is 0.1–12 Hz and phase is 0–1 cycles (1 is the same as 0).
The optional fade-in is 0–10 seconds, rounded once to frames; it
smoothly introduces the modulation from note-on and does not reset at
block boundaries, note-off or a steal fade. It defaults to zero, as does
phase. Pitch routes add their instantaneous fractional frequency offsets;
their aggregate depth including the legacy vibrato cannot exceed 0.04.
A fixed-delay string supports gain routes, but rejects nonzero pitch
routes because its feedback pitch is fixed. Gain depth is 0–1, gain
routes multiply, and they attenuate only. They never raise the existing
voice gain bound. Pitch routes are included in the conservative and
adaptive band-limit bounds; a universal anti-alias guarantee is not
made. Zero-depth and omitted routes take the legacy audio path. This
is a score/Python feature; MIDI controllers and CLI flags are unchanged.
