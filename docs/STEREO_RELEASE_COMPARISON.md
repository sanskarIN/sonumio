# Stereo release regression comparisons

This source-only feature compares two authenticated stereo WAV exports using
Sonumio's existing stereo PCM moments. It is intended to help catch accidental
release changes in channel relationships, not to rank how music sounds.

## Why a second comparison layer?

An individual stereo deliverable might have an acceptable RMS balance and
mono fold-down retention in isolation, yet deteriorate dramatically relative
to a previously approved export. The release comparison reports **signed
changes** between two source-pinned measurements, including cases where the
candidate improves. No audio samples are copied to output or normalized.

The implementation reuses `channel_relationships.py` through
`stereo_delivery.py`; it does not create a second Pearson correlation
implementation or infer physical phase from a centered covariance.

## Measurements and direction

| Field | Definition | Unit |
| --- | --- | --- |
| `correlation_change` | candidate correlation minus baseline | correlation |
| `correlation_drop` | baseline correlation minus candidate | correlation |
| `mono_retention_drop` | baseline fold-down retention minus candidate | fraction |
| `channel_imbalance_increase_db` | candidate L/R RMS imbalance minus baseline | dB |
| `channel_dc_difference_increase` | candidate interchannel DC difference minus baseline | linear amplitude |
| `minimum_channel_rms_drop_db` | 20 log10(baseline minimum-channel RMS / candidate minimum-channel RMS) | dB |
| `lr_balance_shift_db` | change in signed right-vs-left dB balance | dB |
| `frame_difference` | absolute frame-count difference | frames |
| `strong_correlation_sign_flip` | correlation at least T in opposite directions | Boolean |

The sign-flip threshold defaults to 0.5 correlation magnitude. The policy can
change it with `minimum_strong_correlation`. This diagnostic is not a
frequency-dependent phase measurement: stereo waveforms can contain perfectly
legitimate negative correlations. All rules are explicitly opt-in.

Undefined metrics, such as a dB ratio containing a silent reference channel,
are reported as `null`; an enabled gate on that metric fails closed.
Improvements in one-sided deterioration rules have negative signed changes
and do not fail a positive ceiling. The shift in L/R balance is an absolute
change, since moving either direction may be a regression.

## Single-pair command

First compute SHA-256 hashes of both canonical WAVE files using a trusted tool.
The source hashes must be independent and supplied by the caller.

```sh
sonumio-wav-stereo-compare old.wav new.wav \
  --reference-sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef \
  --candidate-sha256 abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789 \
  --policy stereo-regression-policy.json --fail-on-warnings
```

Use a policy document in this canonical, strict format:

```json
{
  "format": "sonumio-stereo-release-comparison-policy-v1",
  "limits": {
    "maximum_correlation_drop": 0.2,
    "maximum_mono_retention_drop": 0.1,
    "maximum_channel_imbalance_increase_db": 3,
    "maximum_channel_dc_difference_increase": 0.03,
    "maximum_min_channel_rms_drop_db": 3,
    "maximum_lr_balance_shift_db": 3,
    "maximum_frame_difference": 0,
    "forbid_strong_correlation_sign_flip": true,
    "minimum_strong_correlation": 0.5
  }
}
```

The parser accepts omission of individual rule fields; omitted rules do not
silently activate. It rejects unknown keys, repeated JSON fields, nonfinite
numbers, and out-of-range thresholds. The report includes the canonical policy
SHA-256, both authenticated source digests and every numeric finding.

## Eight-pair batch

`sonumio-wav-stereo-compare-batch batch.json --fail-on-warnings` uses an
all-or-nothing manifest with `format`, `policy` and `pairs`. Each pair has
`label`, `baseline_path`, `baseline_sha256`, `candidate_path`, and
`candidate_sha256`. Paths are relative to the manifest directory, with no
traversal, symlink leaf or conflicting digest pins. The batch preflights the
aggregate file-size budget before decoding each WAV in order.

**Exit codes:** `0` means authenticated sources, no numerical findings (or
no requested gates); `1` means authenticated sources with enabled numerical
policy failure and `--fail-on-warnings`; `2` means malformed or unverified
input. Failed authentication never emits partial JSON.

## Scientific and security limitations

- Canonical PCM WAV input only; both files are independently SHA verified.
- No sample-rate conversion or channel-map inference. Mismatched sample rate
  and channel count are rejected.
- Correlation is a centered full-programme statistical measurement; it is
  not a physical phase or psychoacoustic-quality measurement.
- Equal-weight stereo fold-down is **not** a mandated surround downmix.
- Comparisons are not proof of model quality, intellectual-property rights,
  listening preference, mastering compliance, or true-peak certification.
- Input is read-only. The output is local JSON; no cloud/network dependency.
- Independent baseline pins must be provided from a trusted verification
  process. The software cannot decide which reference is approved.
