# Authenticated audio-delivery audits in Sonumio

This source-only workflow combines first-party bounded numerical analysis
without writing, re-encoding, resampling, or modifying WAV audio. It is
intended for reproducible **local QA and research**, not as a guarantee of
human listening quality, rights clearance, or broadcast-standard certification.

## What each inspection actually measures

- **Source integrity:** the canonical WAV parser verifies the entire RIFF
  payload, exact file byte count, mandatory padding, clock/channel topology,
  and optional externally pinned SHA-256 before any JSON is returned.
- **Decoded PCM health:** existing `StreamingQualityAccumulator` measures
  sample peak, RMS, DC, clipping occupancy, active-frame fraction, and
  boundary amplitude. Its standard health warnings are reported separately
  from the user's explicit delivery policy.
- **Integrated K-weighted loudness:** the 48 kHz mono/stereo ITU-R BS.1770-5
  numeric reference uses complete 400 ms windows with 100 ms hops and
  absolute/relative gates; not a verified perceptual judgment.
- **Loudness range (optional):** EBU Tech 3342 numeric reference, using full
  3-second windows with 1-second hops, -70 LKFS and -20 LU gates, and
  gated 10th/95th percentiles. Enabled automatically if the policy requires
  a maximum LRA; otherwise remains opt-in to avoid unnecessary processing.
- **Finite-sinc intersample peak (optional):** the independent numerical
  Kaiser-windowed sinc estimator, **not** a calibrated ITU true-peak meter.
  The peak estimator is enabled automatically when a policy requires its
  maximum. Report always states `true_peak_measured: false`.

The integrated-loudness, LRA, PCM-health and finite-sinc meters receive
consecutive frames from **one authenticated WAVE reader**. Each meter has its
own work and memory limits. A combined work preflight rejects overly large
interpolation settings before reading a partial audio stream.

## Input and safety constraints

| Constraint | Value |
|---|---|
| Sample rate | exactly 48,000 Hz |
| Channel topology | mono/stereo only |
| Duration | 1 to 120 seconds |
| WAVE encoding | canonical RIFF integer PCM 8/16/24/32-bit, validated by first-party reader |
| Per-packet frames | 1 to 65,536 |
| Optional interpolation | factor 2, 4, or 8; radius 4–64; Kaiser beta 0–20 |
| Peak work | bounded product count; separate combined work cap |
| Policy bytes | maximum 16 KiB |
| Batch manifest | maximum 64 KiB |
| Batch size | 1 to 8 distinct pinned WAV paths |
| Aggregate batch WAV size | maximum 512 MiB |
| Batch source paths | relative, normalized, within manifest directory |
| Output | single verified JSON record; no media write |

If a source is malformed, has a mismatched SHA, is truncated, names a
symbolic-link leaf, exceeds a limit, or declares an unsupported sample rate,
inspection fails without printing a JSON record. **Numerical policy
violations are not parsing failures**: they yield a verified report listing
which gates failed, with optional CLI exit status 1.

## Policy document

A v1 policy is a UTF-8 JSON object with `format` and `limits` only. Unknown
fields, duplicate object keys, NaN/Infinity, inappropriate boolean numeric
values and contradictory minimum/maximum bounds are rejected. A policy
contains no filesystem paths or external commands.

```json
{
  "format": "sonumio-audio-delivery-policy-v1",
  "limits": {
    "minimum_integrated_lkfs": -25.0,
    "maximum_integrated_lkfs": -20.0,
    "maximum_loudness_range_lu": 14.0,
    "maximum_sample_peak": 0.98,
    "maximum_estimated_peak": 0.99,
    "maximum_absolute_dc": 0.02,
    "maximum_clipping_fraction": 0.0,
    "minimum_frames": 48000
  }
}
```

The numbers are **illustrative**, not mandated broadcast delivery targets.
Users must set them according to their own use case; omitting any threshold
means that metric does not become an implicit delivery rejection.

## Single-file inspection

The installed console entrypoint is `sonumio-wav-delivery-audit`, or:

```powershell
python -m sonumio.audio_core.delivery_audit_cli E:\Audio\mix.wav --policy E:\Audio\delivery-policy.json --expected-sha256 FULL_WAV_DIGEST --include-lra --include-estimated-peak --fail-on-findings
```

The `--expected-policy-sha256` flag pins the **raw JSON bytes** (including
formatting); the report's canonical `policy_sha256` identifies the parsed
numerical rules. The separate `evidence_sha256` digest covers the full
metric and policy report, independent of the path from which the file was
read. `--summary-only` reduces per-window LRA display, but does not weaken
source authentication.

## Batch manifest

A batch manifest anchors a shared policy and each relative WAV filename to
its individually trusted source SHA-256. Values shown below are placeholders;
replace them with real hashes before running:

```json
{
  "format": "sonumio-verified-delivery-batch-v1",
  "policy": {
    "format": "sonumio-audio-delivery-policy-v1",
    "limits": {"maximum_sample_peak": 1.0}
  },
  "sources": [
    {"label": "master", "relative_path": "master.wav", "expected_sha256": "<trusted SHA-256>"},
    {"label": "music", "relative_path": "stems/music.wav", "expected_sha256": "<trusted SHA-256>"}
  ]
}
```

```powershell
python -m sonumio.audio_core.delivery_batch_cli E:\Audio\delivery-manifest.json --fail-on-findings
```

The batch preflights all file paths and sizes, then verifies every WAV in
sequence. No JSON appears until all source files have passed integrity checks.
One source exceeding a **numerical** limit will not hide the other sources'
measured results; the report contains the individual decision for each.
`--summary-only` presents digests and decisions without full per-file metrics.

## Exit status and provenance

| Exit | Meaning |
|---|---|
| 0 | all sources verified, optional delivery thresholds passed |
| 1 | verified source(s), at least one requested numerical limit failed, and `--fail-on-findings` was used |
| 2 | invalid policy/manifest/input, source verification failure, unsupported clock/topology, or analysis work limit |

The report uses explicit `decoded-integer-pcm` stage, not the pre-encoding
float stage of render-time quality gates. This distinction matters because
quantization can alter samples; two reports from different stages should not
be treated as interchangeable.

## Scientific references and caveats

- ITU-R BS.1770-5: <https://www.itu.int/rec/R-REC-BS.1770-5-202311-I>
- EBU Tech 3342: <https://tech.ebu.ch/publications/tech3342>

The current numerical reference does **not** implement waveform audio
normalization, human perceptual testing, broadcast meter compliance, LFE or
surround loudness, a certified BS.1770 true-peak filter, legal metadata,
recording-permission verification, or trained audio generation. Tests verify
what it computes; they do not establish those other properties.

## Development qualification

The four independent evidence sources must all be reviewed:

1. Strict policy parser/gate tests (including malformed JSON and type edges).
2. Single-WAV integration, packet partition invariance and malformed input.
3. Multi-WAV transactional output semantics and safe relative paths.
4. Full Sonumio Python test matrix, source-only distribution build, and
   independent audio-core / Windows checks.

A PR is release-candidate-quality only after these checks pass and the
stacked parent PRs have been merged or equivalently rebased and retested.
