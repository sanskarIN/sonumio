# Procedural polyphonic rendering

The DSP renderer is offline, deterministic for a fixed runtime, and does not
run a music-generation model. It renders independent envelope and modulation
state for up to 64 simultaneous additive voices. It provides four procedural
timbres: keys, pluck, pad, and sine. These are synthesized sounds, not
high-fidelity acoustic instrument models.

## Render a score

Use the `sonumio-instrument synthesize` subcommand with a
`sonumio-polyphonic-score-v1` JSON file. Note start/stop are absolute sample
frames; stop is exclusive and a release tail follows it. Pitch and expression
curves are relative to the note attack. Master gain is explicit and fixed by
default; rendering fails instead of clipping. Verify the exact output using
the optional expected SHA-256 parameter rather than assuming Windows/Linux
floating-point identity.

## Render note-only Standard MIDI

```powershell
sonumio-instrument synthesize-midi score.mid --instrument pluck --sample-rate 48000 --polyphony 16 --output review.wav
```

The existing bounded decoder handles format 0/1 PPQ. Tempo and note velocity
are honored. Exact cumulative tick-microseconds are computed at tempo changes;
each note boundary is rounded once to the nearest output frame (half up).
The CLI requires an explicit timbre for all notes. Program changes,
controllers (including sustain and pitch bend), SysEx, and channel-10
percussion are rejected. The existing sample-instrument MIDI workflow is
unaffected and supports additional features. Do not treat this command as a
General MIDI player.

Output is mono or stereo signed PCM24 at 24, 44.1, 48, or 96 kHz. The RIFF data
chunk omits alignment padding from the PCM length and includes padding in the
enclosing RIFF length. Existing files are not replaced without explicit
overwrite; a failed requested digest leaves existing output untouched.
