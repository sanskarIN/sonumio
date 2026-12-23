# Optional compressor bus for procedural JSON scores

`compressor_bus` is one optional, causal linked RMS compressor for
the completed score signal. The bus runs **after** voice mixing and
the selected time effect: delay or reverb. The existing policy that
active delay and active reverb cannot be combined is unchanged. The
compressor processes the effect's existing tail and adds no frames.
It does not change encoded WAV layout or require any renderer change
for omitted or bypassed scores.

```json
{
  "format": "sonumio-polyphonic-score-v1",
  "compressor_bus": {
    "threshold_dbfs": -20, "ratio": 4, "knee_db": 6,
    "attack_seconds": 0.005, "release_seconds": 0.09
  },
  "notes": [{"identity": "one", "start": 0, "stop": 24000, "key": 64}]
}
```

For the original example:
`sonumio-instrument synthesize examples/polyphonic_compressor_bus.json --output compressed.wav`.

The compressor links both stereo channels (or works in mono) and only
attenuates; it is not a ceiling limiter and adds no makeup, clipping,
oversampling or lookahead. It validates normalized finite samples and
fails closed if an upstream stage violates that contract. An active
bus admits at most 4,000,000 output samples across channels including
any existing effect tail. Programmatic callers can obtain final
`post_mix_compressor_receipt()` for meter data; the score WAV report
retains its existing schema and relays any upstream reverb receipt.

The optional `bypass: true` setting must be a JSON boolean. This
score-level bypass allocates no compressor, unlike the standalone
processor's monitored bypass, and keeps the original transport and
output exactly. All controls are still validated before accepting
the bypass. If supplied, rate and output geometry still come from
the score's `settings`. MIDI does not expose this bus.
