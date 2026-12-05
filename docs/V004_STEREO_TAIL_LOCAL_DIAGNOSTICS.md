# v0.0.4: bounded verified stereo tail diagnostics

## Motivation

Whole-programme Welch stereo band averages can hide a late, short-lived
left/right anti-phase event. This adds a distinct, *tail-local* numerical
report rather than altering the original whole-programme metric or changing
the default behavior of PR #166.

## Source-only CLI

```sh
sonumio-wav-stereo-tail output.wav --tail-frames 48000
sonumio-wav-stereo-tail output.wav --tail-frames 4096 --min-mono-retention 0.5 --min-band-rms 0.01 --fail-on-warnings
sonumio-wav-stereo-tail output.wav --expected-sha256 FULL_FILE_SHA256
```

The CLI prints one JSON document only after fully reading and authenticating
the canonical 48 kHz stereo integer PCM WAV. Exit codes: 0 for successful
inspection, 1 for numerical warnings with the opt-in fail switch, and 2
for invalid source/policy/verification errors (no JSON is emitted).

## Mathematical and engineering contract

- The last `min(total_source_frames, tail_frames)` frames are selected exactly,
  regardless of how the source was packetized. The default is one second;
  the maximum is four seconds at 48 kHz, using a bounded two-channel ring.
- The existing Sonumio Welch Hann-window spectral implementation performs
  the FFT and computes left/right, direct mid/side, complex cross power,
  band RMS, coherence and equal-weight mono-retention estimates. A final
  partial FFT window is included by default *only in this new tool*.
- The output records absolute beginning/end frame offsets, selected-frame
  count, source SHA-256, the nested numerical spectrum and numerical findings.
- Numerical analysis is not proof of WAV integrity. The standalone accumulator
  intentionally produces an unverified report; only the complete canonical
  reader path can attach the full-file verified digest.
- FFT and input work budgets are preflighted; strict mono/unsupported-rate,
  non-finite values, malformed packets and excessive source duration fail closed.
- Numerical reports are deterministic for the same decoded samples, policy,
  and packet-independent ordering. They are not listening quality scores.

## End-aligned temporal supplement

The report also contains nonoverlapping end-aligned time-domain blocks
(default 256 frames, allowed 64–8192), each with absolute frame offsets,
reference RMS, direct mid/side RMS and equal-weight mono retention. The last
block always ends at the exact last source frame; unlike the Hann spectrum
there is no end taper. Use `--min-temporal-retention 0.9 --min-temporal-rms 0.01`
to gate active blocks, or adjust `--temporal-block-frames` to change time
resolution. Silent/quiet blocks below the reference RMS do not generate
temporal failures; they remain reported but unusable. Separate spectral and
temporal findings appear in the JSON. A temporal warning makes `passed=false`.

This is not a frequency-dependent measure. Temporal blocks provide better
time localization but no spectral information; short or quiet events can
still be missed, and arbitrary thresholds are not perceptual standards.

## Limitations

A tail-only measure may miss earlier failures, or dilute very brief failures
within its selected duration. The Hann taper changes sensitivity near the
last exact sample. Coherence is not physical phase; a fold-down retention
metric is a hypothetical equal-weight stereo projection, not surround
downmix advice. This cannot certify true peak, a broadcast loudness standard,
perceived music quality, model originality, or legal source permissions.

Use both whole-programme `sonumio-wav-stereo-bands` and the new tail-local
tool when evaluating an actual release. Follow PR #165 and #166's CI,
Windows, and integration qualification gates; do not publish v0.0.4 merely
because the isolated feature passes.
