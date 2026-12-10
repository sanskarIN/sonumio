# v0.0.4 — source-verified whole-track stereo timeline

## Motivation

A whole-programme stereo average can conceal a brief central cancellation;
an end-only tail inspector cannot see it either. This **additional, not
replacement** feature measures equal-weight mono-fold-down behavior in
fixed PCM-frame windows across the full canonical 48 kHz stereo WAV.

```sh
sonumio-wav-stereo-timeline mix.wav --window-frames 2048
sonumio-wav-stereo-timeline long-mix.wav --adaptive-window --expected-sha256 TRUSTED_FULL_FILE_SHA256
sonumio-wav-stereo-timeline mix.wav --window-frames 256 --min-mono-retention .9 --min-reference-rms .01 --fail-on-warnings
sonumio-wav-stereo-timeline mix.wav --expected-sha256 TRUSTED_FULL_FILE_SHA256
```

Numerical definitions for each nonoverlapping window (absolute frame
offsets `start_frame` inclusive, `stop_frame` exclusive):

- `reference_power = 0.5 * mean(L² + R²)`
- `mid_power = mean(((L+R)/2)²)`
- `side_power = mean(((L-R)/2)²)`
- `mono_retention = sqrt(mid_power/reference_power)` if nonzero,
  otherwise undefined. Exact inverted channels return zero retention;
  identical left/right channels return one.
- An explicitly configured floor suppresses numerical failure findings
  in near-silent windows. Findings are emitted only for usable windows.

Windows start at source frame zero and the final partial window is
included. Every PCM window is buffered once and reduced in float64;
packet partitioning cannot change the grouping or arithmetic.

Limits: canonical 48 kHz two-channel integer PCM, a 96 MiB source
limit, 64–8192 frames per window, at most 4096 reported windows, and
bounded input packets. With the fixed default of 2048 frames, the
report covers up to about 2m 55s. For longer material, use a larger
fixed window or select `--adaptive-window` (not both). Adaptive mode
chooses the smallest window that covers the entire source with at most
4096 records, but never below the default of 2048 frames. The JSON
`window_frames` field is the actual resolution used. Wider windows
may average away very brief cancellation; the command never silently
changes an explicitly requested resolution. For example, a 5-minute
stereo PCM16 source uses 3516-frame windows (about 73 ms). The standalone
numerical accumulator is not
source-authenticated. Full-file digest is attached only after the
existing canonical WAV reader completes identity and SHA-256 checks.

Exit codes: 0 successful verified inspection, 1 numerical warning when
`--fail-on-warnings` is set, and 2 invalid/unauthenticated input (no
JSON). The tool makes no physical phase, perceptual quality, calibrated
loudness, true-peak, audio originality or rights-ownership claims.

The optional joint CLI uses the same reader to obtain its whole-track,
tail and timeline results and publishes all three with one source digest.
Joint analysis retains its existing 120-second spectral work budget.
The old joint JSON schema remains byte-for-byte unchanged when the timeline
is not explicitly requested with `--include-timeline`. Timeline numerical
options without that switch fail closed.

This is a stacked source-only v0.0.4 engineering candidate based on
PR #167, which depends on #166 and integration PR #165. Protected
`main` and the 0.0.3 package version remain unchanged until owner
review, combined CI, audio listening and explicit release approval.
