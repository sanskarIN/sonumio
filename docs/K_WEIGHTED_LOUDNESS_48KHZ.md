# 48 kHz mono/stereo K-weighted programme loudness reference

This module adds a bounded numeric reference for 48 kHz mono/stereo PCM
without changing the established unweighted gated-energy diagnostic.

## Research basis
- ITU-R BS.1770-5 Annex 1, Tables 1 and 2: two 48 kHz biquad stages.
- ITU-R BS.1770-5 Annex 1: 400 ms energy blocks, 75% overlap, strict -70 LKFS
  absolute gate followed by a -10 LU relative gate.
- Audio Engineering Society's loudness guide: frequency weighting, power
  averaging and the limitations of perceived loudness assessments.

Official specification:
https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1770-5-202311-I!!PDF-E.pdf

## Usage

From an installed Sonumio checkout:

    python -m sonumio.audio_core.k_weighted_loudness_cli source.wav --expected-sha256 HEX

For an optional delivery window (LKFS), including a failing exit status:

    python -m sonumio.audio_core.k_weighted_loudness_cli source.wav --min-lkfs -25 --max-lkfs -20 --fail-on-warnings

- The canonical WAV reader authenticates the *entire* file before printing JSON.
- Exit 0: verified input and policy passes (or no policy requested).
- Exit 1: verified input but optional loudness policy failed.
- Exit 2: malformed/unsupported/unverified input, invalid controls, or limit.
- An insufficient-length clip (<400 ms) reports integrated loudness as null.
- Only native 48 kHz mono/stereo is supported; no implicit resampling.
- Filter state and a fixed-size 400-ms power ring are bounded; programme
  duration is limited to 120 seconds and at most 1,197 gating windows.
- No surround channel weights, LFE, loudness range, loudness normalization,
  perceptual verification, or certified true-peak measurement.
- The new report is a numeric *reference*, not a formally certified broadcast
  compliance declaration. It is source-only: no model or dataset is bundled.

## Validation requirements
Run tests/test_audio_core_k_weighted_loudness.py and the entire pytest suite.
Check Linux/Windows source-build gate and malformed input behavior before merge.
Independent SciPy lfilter comparison is a development oracle, not a runtime
dependency. Refuse requests for mismatched sample rates rather than silently
computing wrong LKFS.
