# Sonumio 48 kHz loudness-range reference

Loudness Range (LRA) describes the statistical spread of a programme's
3-second K-weighted short-term loudness measurements. It is **not** the
maximum difference between the loudest and quietest samples, nor a
perceptual measure of musical quality. This reference is intended for
bounded local audio QA and scientific reproduction, not broadcast certification.

## Standards and numerical definitions

- EBU Tech 3342 (2011/2023), *Loudness Range measure to supplement loudness
  normalisation*: <https://tech.ebu.ch/publications/tech3342>.
- ITU-R BS.1770-5 (November 2023), *Algorithms to measure audio programme
  loudness and true-peak audio level*:
  <https://www.itu.int/rec/R-REC-BS.1770-5-202311-I>.

For an already K-weighted mono/stereo stream at **exactly 48,000 Hz**,
Sonumio computes the channel-summed mean-square power in complete 3-second
(144,000-frame) windows, advancing by 1 second (48,000 frames). It uses
the BS.1770-5 48 kHz shelving and RLB filter coefficients, with one state
per biquad delay and channel.

For each power \(P>0\), the corresponding short-term level is:

\[
L = -0.691 + 10\log_{10}(P)\quad \text{LKFS}.
\]

LRA uses a **two-stage gate distinct from integrated loudness**:

1. Keep short-term levels at or above **−70 LKFS** (absolute gate).
2. Compute the mean **linear power** of these retained windows, and obtain
   the corresponding loudness \(L_\mathrm{abs}\).
3. Keep only windows with loudness \(\geq L_\mathrm{abs}-20\ \mathrm{LU}\)
   (relative gate). This is −20 LU, not the −10 LU gate used by BS.1770
   programme integrated loudness.
4. Sort the retained short-term **loudness values** and select the nearest
   10th and 95th percentiles, as in EBU's published MATLAB reference.
   Integer percentile indices use nearest rounding with ties upward.
5. Report \(LRA = P_{95}-P_{10}\), in LU. If no short-term windows survive
   the gates, the result is `null`; a single survivor yields `0` LU.

## Strict constraints and memory use

| Item | Limit / policy |
|---|---|
| Native input rate | exactly 48 kHz (no implicit resampling) |
| Channels | mono or stereo only; 3+ channels rejected |
| Source duration | 1 to 120 seconds |
| WAV input | strictly canonical integer PCM verified to EOF |
| Streaming input | ordered, consecutive immutable `FramePacket` records |
| Maximum packet | 65,536 frames |
| Short-term window | 144,000 source frames (3 seconds) |
| Hop | 48,000 source frames (1 second) |
| Stored power ring | 144,000 float64 values; independent of duration |
| Stored windows | at most 118 for 120 seconds |
| Filter coefficient clock | exactly 48 kHz |
| Overrange | measured numerically; no clipping/limiting applied |

Output is never published before the WAV reader has authenticated its full
RIFF layout, final byte count, and any caller-provided SHA-256. A failed
inspection writes no JSON to standard output and returns status 2. No input
file is overwritten or resampled.

## Usage

For an installed Sonumio package:

```powershell
python -m sonumio.audio_core.loudness_range_cli E:\Audio\mix.wav --summary-only
```

For a verified source with a numerical policy:

```powershell
python -m sonumio.audio_core.loudness_range_cli E:\Audio\mix.wav --expected-sha256 HEXDIGEST --max-lra-lu 12 --min-lkfs -25 --max-lkfs -20 --fail-on-warnings
```

A console script named `sonumio-wav-lra` is provided when this changeset is
installed. `--summary-only` omits per-window records while preserving count,
percentiles, and gate statistics.

| Exit code | Meaning |
|---|---|
| 0 | verified source; specified numerical policy passed, if any |
| 1 | verified source; a requested loudness/LRA policy failed |
| 2 | file/parameter/limit/verification failure; no JSON result |

The absolute loudness measurement on clips shorter than 400 ms is unavailable;
short-term LRA requires at least one complete 3-second window. The command
still reports the verified source's available measurements, but a requested
threshold cannot pass when its required measurement is missing.

## Research oracle and engineering validation

The EBU's example two-level short-term series produce 10, 5, and 20 LU;
these cases have exact power-domain oracles and are included in the tests.
Integration tests cover 997 Hz reference tones, stereo channel summation,
gain changes in decibels, packet partition invariance, quiet and silent
sources, short clips, invalid clocks/channels, malformed WAVs, mismatched
source digests, and JSON publication behavior.

For the reference implementation we deliberately keep 48 kHz fixed rather
than silently reusing tabulated 48 kHz biquad coefficients at another sample
rate; ITU-R BS.1770 explicitly calls for redesign at other sampling rates.

## Scope limitations

This is a **numerical research reference**, not a certified EBU-mode meter,
not a true-peak meter, not a mastering effect, and not an evaluation of
neural audio generation quality. It does not estimate surround/LFE loudness,
segment speech or music, infer listening context, compute loudness in real
time with device latency guarantees, or claim copyright clearance.

A future milestone can add frequency-consistent filter redesign at other
sampling rates, longer streaming windows/durations with numerical-drift
controls, an independent EBU conformance-signal test harness, and optional
integrated loudness/peak/LRA report composition.
