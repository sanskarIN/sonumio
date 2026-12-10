# SHA-verified release waveform alignment reference

This feature detects measurable sample delay, centered amplitude gain,
polarity inversion, and disagreement in delay between three separate
regions of two existing Sonumio WAV exports. It does not shift audio,
normalize, resample, classify instruments, or claim perceptual quality.

## Why this is separate from mixer latency alignment

The existing `sample_mix_alignment` feature compensates **declared**
effect and graph delays. It cannot measure sample displacement in two
separately rendered WAV releases. This tool instead compares the decoded,
fully authenticated PCM at the beginning, middle, and end of the programme.

## Algorithm

For each fixed reference window, the candidate is examined across signed
sample offsets from `-max_lag_frames` through `+max_lag_frames`.
The algorithm subtracts the per-channel mean from the reference, computes
cross-correlation with candidate samples, and normalizes by the local
centered energies of each candidate window. All channels contribute to a
shared normalized score. The chosen lag maximizes the **absolute** score;
its sign is reported separately to detect polarity inversion.

A **positive lag** means that candidate content appears later in time. A
**negative correlation** means polarity inversion at the best lag. The
signed least-squares gain estimate is centered; it ignores constant DC
shift and is not a peak/RMS normalization estimate. Residual RMS represents
after-gain numerical mismatch, not listening quality or model error.

Three deterministic window origins are selected between the search halos.
The signed lag of each window is reported; the maximum-minus-minimum of
usable window lags estimates timing variation. It is **not** a calibrated
sample-clock drift measurement, nor a proof of sample-rate identity.

Silence or constant-DC reference windows are explicitly **unusable** and
are never reported as a perfect match. A requested threshold fails closed
when no usable windows exist; default thresholds are opt-in.

## Usage

Build/package from the corresponding PR branch; run:

```sh
sonumio-wav-align stable.wav candidate.wav \
  --baseline-sha256 TRUSTED_BASELINE_SHA256 \
  --candidate-sha256 TRUSTED_CANDIDATE_SHA256 \
  --window-frames 4096 --max-lag-frames 256 \
  --max-absolute-lag-frames 32 --minimum-absolute-correlation 0.95 \
  --max-window-lag-spread 16 --reject-polarity-inversion \
  --fail-on-findings
```

Exit 0 means inputs verified and no selected numeric limit failed;
exit 1 indicates verified but failing numerical limits when explicitly
requested; exit 2 means unsupported, unverified or malformed input and
**no JSON on stdout**. The inputs are read-only, ordinary, canonical WAV
files; any supplied source SHA-256 must match all file bytes.

## Numeric and security boundaries

- Supports canonical mono/stereo PCM and identical sample rates / channels /
  frame counts, at most 120 seconds of decoded samples per WAV.
- Window size is a power of two between 256 and 8192 frames.
- Lag search radius is 0..1024 frames, with preflight correlation work cap.
- Only three selected windows and a finite lag halo per window are stored.
- The existing strict Sonumio `WavPacketReader` authenticates the complete
  RIFF, PCM data, and SHA-256 (no partial JSON on unexpected truncation).
- Different-length releases are **rejected**, not time-stretched or cropped.
- The normalized score is numerical evidence, not a content-identity proof;
  periodic signals can have ambiguous equally strong lag peaks.
- A source may be fully verified but numerically different as intended.
  There is no broadcast certification or human quality judgment.

## Regression plan

Tests cover exact signed delay, gain, inverted polarity, stereo correlation,
noise, all-silence / DC reference handling, malformed or nonfinite arrays,
clock mismatches, packet partition invariance, hash mismatch, policy limits,
and CLI exit status and stdout integrity.

This enhancement is independent of the existing peak/LKFS/LRA acceptance
rules. It is intended to be stacked after the verified release comparison
PR, with branch retargeting and cross-platform CI after each parent merges.
