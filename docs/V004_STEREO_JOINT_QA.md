# v0.0.4: single-pass authenticated stereo quality checks

Whole-programme and tail-local diagnostics used to require two independent
reads of the same WAV pathname. Between reads, even an ordinary user could
replace a source, leaving two numerical reports describing different bytes.
The new `sonumio-wav-stereo-qa` command reads the complete file **once** and
authenticates the shared SHA-256 before publishing a combined JSON report.

## Use

```sh
sonumio-wav-stereo-qa output.wav
sonumio-wav-stereo-qa output.wav --expected-sha256 KNOWN_FULL_FILE_SHA256
sonumio-wav-stereo-qa output.wav --tail-frames 4096 \
  --temporal-block-frames 256 --min-temporal-retention 0.9 \
  --min-temporal-rms 0.01 --fail-on-warnings
```

Both nested reports retain their existing v1 schemas:

- `whole`: source-authenticated, programme-wide Welch stereo spectrum.
- `tail`: source-authenticated final-frame suffix analysis and local,
  end-aligned, nonoverlapping time-domain blocks.
- `source_sha256`: the same full-file authenticated SHA for each report.
- `passed`: all enabled whole-programme and tail-local numerical checks pass.

The default whole-programme spectrum omits its final short window for
backward compatibility. The tail report uses the opt-in padded final
window from PR #166 and end-aligned temporal blocks from PR #167. The
numerical threshold gates are *opt-in*.

Outputs are source-only JSON; no audio or trained weights are produced.
A trusted expected SHA-256 is optional. Without a trusted external pin, the
returned digest identifies the bytes read but does not establish the source's
legal provenance or authenticity relative to an external reference.

Exit status 0: validated source and no enabled numerical failures.
Exit status 1: validated source with numerical failures, only if
`--fail-on-warnings` is supplied. Exit status 2: invalid input, unsupported
WAV, failed verification, or invalid options; **no JSON on status 2**.

## Validation / limitations

- Strictly 48 kHz stereo canonical integer-PCM WAV, using the existing
  full-file source identity protections; no arbitrary format interpretation.
- Packet sizes are bounded, whole FFT work is capped, and tail retention
  cannot exceed 192,000 frames (four seconds). The combined operation
  preflights the source geometry before processing packets.
- Regression tests compare both nested dictionaries against the two
  independently executed single-purpose inspectors for identical bytes,
  assert just one canonical WAV reader, test packet invariance, short files,
  mismatched SHA fields, numerical warning exit codes and silent failure.
- A whole-programme correlation or spectral coherence is **not** a
  physically measured phase angle, certified true peak, perceptual score,
  or proof of adequate stereo mastering. Tail-only checks miss preceding
  failures and narrow time windows have limited frequency resolution.
- Manual listening, cross-platform release qualification and owner approval
  remain separate v0.0.4 gates. Source package version stays at 0.0.3.

Dependency order: PR #165 integration candidate, PR #166 padded stereo
spectrum, then PR #167 local and combined verified QA. Do not merge
incompatible component PRs twice or publish a v0.0.4 pre-release
until that dependency chain has passed owner review.
