# Score synthesis: opt-in streaming WAV formats

Keep the existing score renderer and choose the WAV encoding explicitly:

    sonumio-instrument synthesize score.json --output output.wav --wav-format pcm16
    sonumio-instrument synthesize score.json --output output.wav --wav-format pcm24
    sonumio-instrument synthesize score.json --output output.wav --wav-format float32

Omitting the flag preserves the existing in-memory PCM24 export, bytes and
report fields. Explicit pcm24 streams through the same strict transport as
the other options but preserves the original score's symmetric PCM24
quantization. PCM16 uses the transport's conventional signed 16-bit mapping;
Float32 writes little-endian IEEE binary32 with a fact frame count. Existing
PCM-only importers do not gain Float32 support. The flag is not available on
synthesize-midi or the separate sample mixer.

The score's rate, channel layout, gain, output frame count and any reserved
effect tail still come from the authored JSON. Each renderer block is
validated in frame order before the writer stages it. Memory is bounded by
the existing score input limit, one renderer/encoding block and the writer's
incremental checksum read; no memory mapping and no complete WAV bytes are
allocated or required on the opt-in path. The score caps blocks at 16,384 frames; the writer hashes its staged file in chunks of at most 1 MiB. Output size and duration
limits still apply. Bad geometry, incomplete frames, non-finite or
over-range signal, failed effect-tail validation or a mismatched requested
output hash must not publish the destination. Receipt fields add the exact
format, byte count, hash, source identity and quantization mode.

The file is published from a sibling scratch file after the full receipt and
hash checks. Without --overwrite the writer uses an atomic hard-link
create-if-absent. It fails closed when the destination filesystem cannot
provide that operation, as expected on exFAT, including ordinary E: exFAT
locations. Choose a capable filesystem for no-clobber creation. Use
--overwrite only when you explicitly intend to permit replacement. It uses
the existing replace operation, never an implicit fallback. Keep output
directories local and developer-controlled.

All formats are offline output. Different platforms and numeric runtime
versions are not promised identical synthesis. Exact PCM24 parity is for
the same source, runtime and score, including canonical RIFF alignment.
