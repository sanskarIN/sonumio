# Complementary HPSS stem archive (source-only experimental DSP)

This optional Sonumio feature turns an **existing local integer-PCM WAV** into
one portable, SHA-256-verifiable archive containing `harmonic.wav`,
`percussive.wav`, and a canonical `manifest.json`. The two stems share the
source's sample rate, channel count, and exact frame count. Internally the
existing CPU median-filter STFT separator computes complementary masks.

The archive is **not** proof of instrument identification or perfect source
separation. It contains no neural weights, trained models, or downloaded
sound samples. It does **not** authorize copying or redistribution of a
third-party source recording. Source checksums are byte fingerprints, not
cryptographic signatures, provenance attestations, or licenses.

## Standalone CLI

```sh
python -m sonumio.audio_core.hpss_bundle_cli hpss-export \
  --source original.wav --source-sha256 <sha256> \
  --output original-hpss.zip --output-bits 24 \
  --n-fft 1024 --hop-frames 256 \
  --harmonic-median-frames 17 --percussive-median-bins 17 \
  --mask-power 2 --dither-seed 42

python -m sonumio.audio_core.hpss_bundle_cli hpss-verify \
  --source original-hpss.zip --expected-sha256 <sha256>
```

The same commands are registered as `sonumio hpss-export` and
`sonumio hpss-verify` by the top-level CLI. They fail closed for malformed
input, unknown fields, incorrectly sized audio, unexpected ZIP members,
compressed/encrypted archives, symlinks, digest mismatches, and unsafe output
replacement. They never extract files. Existing destinations require
`--overwrite`; missing parent directories require `--create-parent`.

## Archive wire contract

1. A ZIP_STORED container with no archive comment, no extra metadata,
   canonical fixed timestamps, canonical Unix file mode, and no ZIP64.
2. Exactly three stored entries in order: `manifest.json`, `harmonic.wav`,
   and `percussive.wav`. Names are checked *before* member data is read.
3. Canonical JSON containing the original **decoded float32 audio digest**,
   sample geometry, output integer-PCM bit depth, dither seed, DSP settings,
   diagnostic report, and the two member SHA-256 hashes and byte lengths.
4. Strictly bounded total ZIP and per-member bytes. The verifier checks
   declared sizes, CRC, hash, PCM RIFF clocks, and a full canonical ZIP replay
   against the exact original bytes.
5. All exported WAVs contain the original time base. An archive cannot claim
   another sample rate, channel count, or frame length without being rejected.

The ZIP format is deterministic for the **same numerical runtime and input
bytes**. A different NumPy or Python floating-point implementation may
produce different DSP samples; a SHA-pinned result is not a cross-version
promise. Integer PCM output is quantized; its *samplewise* sum may differ
slightly from the original float32 source even when the underlying STFT
masks reconstruct accurately in floating point.

## Resource limits and operational behavior

- Source input is bounded by Sonumio's existing verified regular-file PCM
  snapshot reader (24 MiB float32 allocation budget).
- The new archive output is bounded to 64 MiB, including 24 MiB per stem.
- The separator retains its own spectrum, median-filter, and operation
  ceilings. Archive preflight happens before the expensive FFT when the
  declared PCM output would already exceed the requested budget.
- All publication is a single archive file, staged on the destination
  filesystem, synced, re-read and SHA-checked, then atomically linked or
  replaced. No incomplete pair of WAV files can be mistaken for a complete
  operation. An adversarial multi-process filesystem is out of scope.

## Design trade-offs and future research

This is a **reference algorithm** with Hann-window STFT, bounded local
medians and complementary soft masks. It is suitable for debugging,
prototyping, and numerical study, but not a trained music-stem separator.
The archive is intentionally incompatible with Sonumio's original procedural
sound-pack protocol: a source-separation archive does not contain an original
instrument-generation recipe, so claiming replay verification would be
misleading. Keep these provenance categories distinct.
