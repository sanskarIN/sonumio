# Frequency-dependent stereo fold-down diagnostics

Sonumio's ordinary stereo health meter reports full-programme correlation
and mono retention. Those totals can conceal severe cancellation confined to
a specific frequency range. The `stereo_band_spectrum` reference reports
separate, fixed-band stereo metrics using a Welch-style cross-spectrum.

This new analysis is **read-only** and does not alter, normalize, remix,
filter, or otherwise render the input. It is a numeric mastering QA tool,
not a classifier, trained model, auditory study, physical phase measurement,
or a certified broadcast-quality declaration.

## Method and scientific basis

The first implementation is deliberately limited to canonical **48 kHz
stereo PCM**. The stream is divided into periodic-Hann windows of 1,024
frames, with a 512-frame hop. For a 48 kHz source the default frequency
bands cover:

| Index | Hz | Example reading |
|---|---:|---|
| 0 | 0–125 | Very low bass / DC |
| 1 | 125–500 | Low-frequency body |
| 2 | 500–2,000 | Low-mid content |
| 3 | 2,000–6,000 | Presence |
| 4 | 6,000–12,000 | High-frequency energy |
| 5 | 12,000–24,000 | Uppermost spectrum |

The partitions are **analysis bins**, not perceptual frequency bands.

For each window, Sonumio computes one-sided, window-normalized
periodograms of left and right PCM, their complex cross-spectrum, and the
**direct** mid `(L+R)/2` and side `(L−R)/2` spectrum. Using the direct
mid/side FFT instead of subtracting large left/right/cross powers avoids
spurious residuals for nearly opposite-polarity signals.

For each band, the power spectrum integrates to approximately Hann-windowed
mean-square PCM. Band energy is averaged over the same complete windows.
The following quantities are reported:

- `left_rms`, `right_rms`: square roots of corresponding band powers.
- `mono_rms`, `side_rms`: square roots of direct mid/side band powers.
- `reference_rms`: square root of the mean of independent L/R band powers.
- `mono_retention`: `mono_rms / reference_rms`, or null if undefined. A value
  near zero indicates strong equal-weight mid cancellation **in that band**.
- `coherence_magnitude_squared`: the magnitude-squared band-aggregate cross
  power divided by L/R band powers, bounded to `[0,1]`; null on silent
  channels. Coherence measures stable spectral relationship, *not sign*:
  two perfectly inverted channels can still have coherence 1.
- `cross_power_real` and `cross_power_imag`: real and imaginary parts of
  band-integrated one-sided complex cross power.

The band-integrated coherence is not interchangeable with either a human
phase meter or SciPy's unweighted average of per-frequency coherence. The
implementation uses the standard `abs(Pxy)**2/(Pxx*Pyy)` relationship on
aggregated cross and auto powers, with explicitly declared integration.

References: [SciPy Welch documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html), [SciPy cross spectral density](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html), and [SciPy coherence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html).

## Command-line inspection

With Sonumio installed:

```sh
sonumio-wav-stereo-bands mix.wav --expected-sha256 <lowercase-hex-64>
# Opt in to an additional window for the last overlapping tail:
sonumio-wav-stereo-bands mix.wav --expected-sha256 <lowercase-hex-64> --include-partial-tail
```

To request optional numerical limits:

```sh
sonumio-wav-stereo-bands mix.wav --min-mono-retention 0.55 --min-band-rms 0.0001 --fail-on-warnings
```

All checks are opt-in; an absent gate cannot silently reject a WAV. A band
with too little measurable reference energy fails a requested gate instead
of claiming a reliable numeric value.

- Exit `0`: authenticated input and all explicitly requested gates pass.
- Exit `1`: authenticated input but one or more requested numerical gates
  fail and `--fail-on-warnings` is enabled.
- Exit `2`: malformed, unsupported, unverified or over-budget input.

No JSON is printed until the WAVE reader finishes its full source
verification. If an expected SHA-256 pin is supplied, the exact complete
file must match. The report distinguishes `source_verified` (cryptographic
integrity) from numerical signal quality.

## Resource bounds and edge behavior

- Input: exactly 48 kHz, two channels, integer PCM in Sonumio's canonical
  WAVE reader, at most 120 seconds.
- FFT size: powers of two from 256–8192, hop 1..FFT size, 2–33 strict edges
  covering the entire 0–24 kHz frequency range.
- Packet size: at most 65,536 decoded source frames.
- Analysis budget: at most 80,000 windows and 160 million frame-products.
- Memory: O(FFT size + largest packet), not O(audio duration).
- Optional `--include-partial-tail` includes a final zero-padded analysis
  window for remaining real frames after the last complete hop. It can
  reveal cancellation near the end of a clip that the final complete
  Hann window attenuates. The default remains unchanged. This does
  **not** establish full sample-peak coverage or an audible defect.
  Because it still averages over every window, a defect confined
  to the final few hundred samples can remain diluted in long audio.
- `partial_tail_window_added` explicitly records that the optional
  extra window contributed to the report, while the previous
  `short_zero_padded_window` denotes clips shorter than one FFT.
- A shorter-than-one-window clip uses exactly one zero-padded analysis
  window. Longer clips omit the undeclared final partial segment, and the
  report states the number of omitted tail frames.
- Numerical results are deterministic across packet partitions. They
  depend on window, FFT, band edges and the input PCM contents.

## Research and validation

The tests cover coherent, inverted, muted and statistically independent
stereo, exact packet-size invariance, cancellation in one band but not
another, resource limits, short clips, and malformed input. An independent
SciPy Welch/CSD oracle compares all one-sided band powers with the Sonumio
reference, while production uses only Sonumio's existing NumPy dependency.

Do not interpret band coherence as proof of physical interchannel phase,
psychoacoustic preference, speaker problems, copyright provenance, or AI
model quality. For audible decisions, use controlled listening tests.
