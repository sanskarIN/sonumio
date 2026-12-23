# Voice envelopes in JSON scores

The two opt-in controls live at different scopes:

| JSON property | Scope | What it controls |
| --- | --- | --- |
| notes[].amplitude_envelope | One additive note | Replaces that note's gain ADSR with ADSHR |
| timbres.<preset>.operator_envelope | One custom FM timbre | Shapes the modulation index for every note using that definition |

The score format remains sonumio-polyphonic-score-v1. Existing scores need no
migration and their omitted controls still use the original defaults. The
options do not affect synthesize-midi, WAV formats, effects order, or report
fields. This feature is available through the existing synthesize subcommand:

~~~powershell
sonumio-instrument synthesize examples/polyphonic_score_envelopes.json --output envelopes.wav
~~~

A 24 kHz stereo example holds an additive tone on the left and uses the
custom FM timbre on the right. The second FM note releases during its index
attack so you can hear the effect of the shorter gate.

## Common stage object

Both controls require these keys when present:

| Field | Unit / range | Meaning |
| --- | --- | --- |
| attack_seconds | Seconds, 0–10 | Rise to full level |
| hold_seconds | Seconds, 0–10 | Stay at full level before decay |
| decay_seconds | Seconds, 0–10 | Move from full to sustain |
| sustain_level | Ratio, 0–1 | Level while held after decay |
| release_seconds | Seconds, 0–10 | Fall from the level at the actual key-up |

Duration values are counted from the note's own start and quantized once to
nearest sample, half upward. The note's start and stop themselves remain
absolute sample frames. A short gate can release during attack, hold, or
decay. A level ratio is neither a percentage nor decibels. Booleans,
non-finite numbers, unknown properties, and duplicate keys are rejected.

Optional attack_curve, decay_curve, and release_curve set the permitted
curves. For amplitude, the defaults are linear, exponential, exponential
respectively; all three stages accept linear, smooth or exponential. For FM,
smooth is the only supported curve and is the default for all three; attack,
decay and release must each be at least 0.010 seconds. The FM hold may be zero.

## Additive amplitude

Place the stage object directly on the note under amplitude_envelope. A
score can mix controlled and uncontrolled notes of the same timbre. Setting
amplitude_envelope on an FM, subtractive, modal or plucked-string voice fails
before output creation. Eligibility comes from the effective model after any
custom timbre replacement, not from the name written on the note.

The configured release replaces the amplitude tail and must fit within a
declared duration_frames. The gain envelope does not change oscillator
phase, and the normal voice-steal fade still applies. Existing LFO gain and
expression controls remain separate multipliers.

## FM operator

Place operator_envelope on a timbre with model fm. Its shape is the stage
object; index_floor_ratio is optional, defaults to 0, and must be between
0 and 1 inclusive. The index starts at that fraction of the existing
velocity-adjusted FM index, then the envelope moves it toward full index.
Key-up returns it to the same floor. A floor of 1 preserves fixed-index FM.
The timbre's regular envelope remains its carrier gain ADSR, and the index
envelope never adds a second audible tail.

The index shape cannot be used on additive or other models, nor on a note
directly. To vary FM envelopes by voice group, use distinct supported custom
timbre keys. Programmatic callers can still use FMEnvelope directly. See
[FM operator envelope](POLYPHONIC_FM_OPERATOR_ENVELOPE.md) for DSP limits.
