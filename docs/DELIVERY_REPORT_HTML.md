# Sonumio offline audio-QA report viewer

This feature turns **existing Sonumio JSON evidence reports** into readable,
self-contained, printable HTML. It is intended to help review mastering
experiments, source-only delivery checks, and differences between successive
releases without a listening tool, cloud service or web application.

## Source provenance: two different checks

Sonumio's verified WAV analyzers authenticate each canonical input WAV
before emitting JSON. This HTML converter **does not reopen the WAV**.
It validates a user-supplied SHA-256 over the **complete JSON report file**,
rejects unsupported report schemas, and renders escaped evidence with a
visible provenance statement. It does not establish the truth of arbitrary
JSON claims. A trusted report digest should be obtained from a separate
review or CI pipeline, not generated from untrusted data at the moment of
conversion merely to make a bad file pass.

To generate a pinned QA viewer:

```sh
# SHA256 needs to be the SHA256 digest of the full JSON file bytes.
sonumio-audio-report report.json --expected-report-sha256 TRUSTED_DIGEST > report.html
```

In PowerShell, the output may be redirected to a file using standard shell
redirection. Be aware that **shell redirection can create an empty file even
when the command exits with error**. Only use the HTML artifact after exit 0.
On malformed or unverified report content the command exits 2, prints a
clear stderr explanation, and does **not print partial HTML**.

## Supported report schemas

The renderer explicitly recognizes these versioned protocols, and rejects
unknown protocols rather than trying to render arbitrary nested objects:

| Source report | Key evidence shown |
|---|---|
| Verified delivery audit | Full source SHA-256; PCM peak/RMS/DC/clipping; LKFS, LRA, optional sinc peak; findings |
| Verified release comparison | Baseline/candidate digests; numerical change table; policy findings |
| Verified release waveform alignment | Signed lag, polarity correlation, centered gain and window timing |
| Verified batch delivery audit | Source inventory, pass/fail counts, per-file findings |
| Verified batch release comparison | Pair inventory, delta counts and per-pair findings |

All HTML content is produced from a prevalidated in-memory tree. Untrusted
strings are escaped with the Python standard library HTML encoder. Numerical
values are verified finite and bounded. The document contains no network
references, scripts, remote stylesheets, fonts or media. Its restrictive
Content Security Policy forbids scripts, forms, network resource loading,
and embeds. Static CSS is the only inline style used.

## Failure semantics and resource limits

- Raw JSON report limited to 2 MiB and must match a trusted lowercase SHA256.
- Duplicate JSON keys, nonfinite JSON constants, unknown protocol names,
  wrong table/metric types, missing source digests and incorrect verified
  flags are rejected.
- Numerical findings lists have a 4096-row cap. Batch summaries have 8
  source/pair maximum, and alignment views contain at most 3 windows.
- Labels are bounded length and HTML escaped. Source digest fields accept
  only 64 lowercase hexadecimal characters.
- No request modifies source files or produces a WAV, weights file, trained
  model, broadcast compliance certificate, or perceptual quality score.
- The report's pass/fail result is the original **numerical policy outcome**,
  not any listening test or recommendation about music quality.

## User experience

The layout is responsive for mobile/desktop and printable with an explicit
status, stable provenance data, a metric card region, and accessible HTML
tables. It remains readable without JavaScript. Print CSS avoids decorative
shadows, maintains legible labels, and discourages breaking a metric card
across pages. The source WAV SHA and pinned JSON SHA are always visible.

## Testing and release qualification

The regression suite covers all five supported report versions, duplicate
keys, input hash corruption, script-tag injection, false verification
claims, malformed findings, invalid numbers, oversized inputs, symlink
refusal, missing files, and deterministic repeat rendering.

Full repository Python tests, Windows/Ubuntu source-only build checks, and
binary-free package entrypoint smoke tests must pass before this feature is
considered ready for merging. This viewer is stacked after the audio
release-alignment PR and should be retargeted and re-tested after that parent
merges. No new external runtime dependency is required.
