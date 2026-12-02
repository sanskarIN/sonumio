# Sonumio verified stereo numerical delivery QA

This feature measures fold-down retention, channel-centered correlation,
left/right RMS imbalance and channel DC difference for canonical stereo
PCM. It reuses the existing, first-party `channel_relationships` streaming
accumulator: no second, incompatible correlation estimator is introduced.

## Measurement meaning

`centered_correlation` is the Pearson product-moment correlation between
the left/right channels, after subtracting each channel mean. This is **not**
a measurement of absolute physical phase, a proof of channel polarity, or
an audible quality score. It is a useful numeric warning signal:

- +1 describes channels with identical centered variations.
- 0 describes unrelated centered variations.
- -1 describes equal but inverted centered variations, which may cancel
  in equal-weight mono summation.
- A silent or constant-DC channel has undefined centered correlation, `null`.

`equal_mix_retention` compares the RMS of `(L+R)/2` with the root-mean-square
reference channel energy, expressed as a bounded linear fraction. It is a
**hypothetical equal-weight downmix**, not a surround matrix, broadcast
standard or definitive listening test. A perfectly inverted pair has
zero mono retention. Source material may intentionally have wide or
anti-correlated stereo fields; thresholds are opt-in and domain-specific.

`channel_imbalance_db` is `20*log10(max(left_rms,right_rms)/min(...))` when
both channel RMS values are positive. If one channel is silent the ratio is
undefined and a requested maximum gate fails closed. Two silent channels
get zero numerical RMS imbalance, but correlation/mono-retention remain
undefined and an explicit minimum-channel-RMS gate can reject silence.

`channel_dc_difference` is `abs(left_mean-right_mean)` in normalized PCM
units. The source data are decoded from an authenticated local PCM WAV.

## Strict numerical policy

Example policy JSON (thresholds are illustrative, not certified targets):

```json
{
  "format": "sonumio-stereo-numerical-delivery-policy-v1",
  "limits": {
    "minimum_centered_correlation": -0.3,
    "minimum_equal_mix_retention": 0.65,
    "maximum_channel_imbalance_db": 9.0,
    "maximum_dc_difference": 0.03,
    "minimum_channel_rms": 0.001
  }
}
```

All five gates are optional, so an empty policy inspects without numerical
rejection. A requested limit rejects `null`/undefined measurements instead
of treating absent values as zero. Reports include the source WAV digest,
canonical policy digest, full channel relationship evidence, and named
findings with units and relation.

## Single WAV command

```sh
sonumio-wav-stereo release.wav \
  --expected-sha256 TRUSTED_WAV_SHA256 \
  --policy stereo-policy.json --fail-on-findings
```

Exit 0 means the WAV is verified and numerical gates pass (or not requested).
Exit 1 means the WAV was fully verified but explicit numeric gates fail.
Exit 2 means invalid policy, unsupported topology, corrupt/unverified WAV,
or other failed preflight; **no JSON is emitted on stdout**.

## All-or-nothing batch

A strict batch manifest can name at most eight local `.wav` files under its
folder, each with its own trusted SHA256:

```json
{
  "format": "sonumio-stereo-verified-batch-v1",
  "policy": {"format":"sonumio-stereo-numerical-delivery-policy-v1","limits":{"minimum_equal_mix_retention":0.6}},
  "sources": [
    {"label":"music","relative_path":"exports/music.wav","expected_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
  ]
}
```

The `a` characters are **placeholders**: the tool will reject any file
whose actual hash does not match a trustworthy independent digest.
Use `sonumio-wav-stereo manifest.json --batch --fail-on-findings`.

Source paths must remain within the manifest directory and are validated
using Sonumio's existing strict relative-name and ordinary-file checks.
Inputs are read sequentially with a bounded aggregate source-byte budget.
If any source fails authentication, the entire batch exits with no JSON;
if every source is verified but one numerical rule fails, a **complete**
report with individual findings is available.

## Resource and provenance limits

- Exactly two PCM channels, 8 kHz to 192 kHz sample clock supported by the
  canonical WAV reader; no guessed surround layout.
- At most 120 seconds per WAV, bounded packet size 1..65536 frames.
- Streaming moments use O(channels²) retained state, not full PCM arrays.
- Strict policy JSON and batch manifest byte caps; duplicate JSON keys,
  NaN/Infinity, invalid thresholds, missing source digests and path
  traversal are rejected before any success response.
- The tool does not rewrite or remix WAVs, render assets, use ML model
  weights, infer recording rights, or certify audible mono compatibility.

## Qualification

Unit tests cover correlation +1, -1 and undefined, exact equal-mix
retention, RMS imbalance, DC, silence, malformed numeric gates, strict JSON,
bounded batch records, source SHA mismatch, real mono mix cancellation and
packet partition invariance. Run the complete Python test matrix and the
source-only clean-build gate on Linux and Windows before merging.

This is stacked after the offline QA HTML feature. The HTML converter is
extended to display the new verified stereo and batch report formats, while
explicitly stating it only verifies the pinned JSON report, not the WAV.
