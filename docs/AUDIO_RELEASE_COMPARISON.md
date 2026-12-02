# Source-verified Sonumio audio release comparisons

This development feature compares two **verified, decoded** canonical PCM
WAV releases by numerical deltas. It is useful for detecting an accidental
gain change, increased clipped-sample fraction, changed duration, increased
intersample peak estimate, and altered loudness dynamics. It does **not**
prove that music sounds better or worse. It never trains or runs a model.

## Inputs and trusted provenance

The baseline and candidate must be 48 kHz mono or stereo canonical integer
PCM. Each file is independently authenticated through the existing strict
WAV reader; the final SHA-256 digest is compared with a caller-supplied pin.
A public comparison result is not created until **both** files verify.
The tool doesn't rewrite either WAV.

The single-pair command requires both trusted digests:

```sh
sonumio-wav-compare baseline.wav candidate.wav \
  --baseline-sha256 TRUSTED_BASELINE_SHA256 \
  --candidate-sha256 TRUSTED_CANDIDATE_SHA256 \
  --policy comparison-policy.json --fail-on-findings
```

The CLI exits 0 for verified data and passing numerical gates, 1 for a
verified numerical regression when `--fail-on-findings` is enabled, and 2
for malformed, unverified, or unsupported inputs. Exit 2 emits no JSON on
stdout. Without `--fail-on-findings`, numerical failures still return a
complete report with `passed: false`.

## Explicit comparison policy

The format key is `sonumio-audio-delivery-comparison-policy-v1`, and all
numerical gates are **opt-in**. Example:

```json
{
  "format": "sonumio-audio-delivery-comparison-policy-v1",
  "limits": {
    "maximum_abs_integrated_shift_lu": 1.0,
    "maximum_momentary_increase_lu": 2.0,
    "maximum_lra_increase_lu": 3.0,
    "maximum_sample_peak_increase": 0.1,
    "maximum_estimated_peak_increase": 0.1,
    "maximum_absolute_dc_increase": 0.01,
    "maximum_clipping_fraction_increase": 0.001,
    "maximum_abs_rms_shift_db": 2.0,
    "maximum_abs_frame_delta": 0,
    "require_same_frames": true,
    "require_same_channels": true
  }
}
```

These thresholds are **illustrative values only**, not broadcast
conformance rules or scientifically established quality limits. The caller
must choose bounds based on the expected production process. A missing
metric fails an explicitly requested gate, rather than becoming zero.

- Integrated LKFS: absolute change in loudness units in either direction.
- Momentary and LRA: only **increases** are flagged by their respective
  limits; decreases are still shown in the delta report.
- Sample and finite-sinc estimated peak: additive linear-amplitude change.
  The finite-sinc measurement is **not certified true peak**.
- DC: additive increase in absolute channel-mean offset.
- Clipping: absolute change in clipped-sample fraction; *increase* only.
- RMS: `20*log10(candidate_rms / baseline_rms)`, with an absolute limit.
  If just one source has zero RMS the ratio is undefined and a requested
  threshold fails closed.
- Duration: signed frame difference; same-frame and same-channel checks are
  enforced by default, independently of optional numeric thresholds.
- Sample rate mismatch always fails; measurement units only have meaning
  on a common decoded sample clock.

The report includes source hashes, both audit digests, a canonical policy
hash, each signed numeric delta, findings with units and relations, and a
receipt digest. `--include-audits` includes full source reports at increased
JSON output size. Comparisons can enable LRA and finite-sinc estimates by
CLI flags; a gate requiring either metric automatically enables it.

## Bounded all-or-nothing multi-pair comparison

The batch CLI accepts 1–8 file pairs below the manifest directory. Each
source must have a separately trusted SHA-256. Paths are POSIX-style
relative `.wav` names, with traversal, URLs, ambiguous separators and
absolute paths rejected. The resolved file must remain inside the manifest
directory. Total preflight source bytes are capped at 512 MiB. A corrupted
file in *any* pair prevents publishing the entire batch report.

Example (replace every 64-character placeholder with real digests):

```json
{
  "format": "sonumio-verified-release-comparison-batch-v1",
  "policy": {
    "format": "sonumio-audio-delivery-comparison-policy-v1",
    "limits": {"maximum_sample_peak_increase": 0.05}
  },
  "pairs": [
    {
      "label": "music-master",
      "baseline_path": "stable/master.wav",
      "baseline_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "candidate_path": "candidate/master.wav",
      "candidate_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    }
  ]
}
```

Run:

```sh
sonumio-wav-compare-batch manifest.json --fail-on-findings
```

The example digest values are placeholders; the manifest only authenticates
real files if they match their actual independently computed SHA-256 digests.

## Computational limits and validity

This feature reuses Sonumio's existing first-party `delivery_audit` reader
and meters, constrained to their caps: canonical 48 kHz mono/stereo,
120-second numeric window, bounded packets, and preflight interpolation work.
It does **not** mix, encode, transform, normalize, or resample source audio.

The comparison method is not sound-design quality scoring. High LRA, low
RMS, or increased peak amplitude might be intended artistic choices.
A report is evidence of measurable differences and exact source identity,
not a recommendation about musical quality, mastering appropriateness,
compliance with local broadcast laws, or training dataset rights.

## Regression qualification

The tests must cover policy field bounds and strict duplicate-key JSON,
missing numerical values, RMS zero semantics, packet-size changes, real
canonical WAV authentication, digest mismatch, source path confinement,
no partial stdout for batch corruption, multi-pair findings, source-build
entrypoint installation and the full Python/Windows/Ubuntu CI matrix.

**Merge order:** #155 (48 kHz weighted loudness) → #156 (LRA) →
#157 (verified delivery audit) → this comparison PR. Retarget each stacked
PR after its parent lands and rerun the branch-protection suite.
