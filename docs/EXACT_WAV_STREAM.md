# Exact-frame streaming WAV export

The existing WavPacketWriter accepts a second, opt-in ExactWavStreamSpec
alongside WavPacketSpec. Existing PCM packet mode is unchanged, including
its maximum rather than exact frame contract, legacy PCM encoding,
headroom and optional seeded TPDF. No renderer, JSON, CLI, loader or
release setting is changed by this interface.

Exact mode takes sample rate, mono or stereo channel count, exact
positive frame count and an explicit encoding: pcm16, pcm24 or float32.
The writer accepts successive fixed-clock FramePacket inputs or raw
float32/float64 channel-first arrays via push_samples(start_frame, samples).
Raw mode checks finite normalized [-1,+1] samples before narrowing.
Preconstructed packets are checked at their already canonicalized sample
precision. Out-of-range material is rejected, not saturated. No automatic gain or
dither is applied.
Integer rounding and endpoint mapping reuse the standard Sonumio PCM
encoder. Float32 writes interleaved little-endian IEEE binary32,
preserving sign bits such as negative zero. Float WAVE is written with
the proper format tag, extended fmt length, zero extension bytes and
a fact chunk containing the frame count per channel. Existing PCM readers
still intentionally reject float input.

Each contiguous block is bounded to the existing 65,536-frame transport
cap. Exact mode uses the same overall 96 MiB RIFF file cap, and never
keeps the entire WAV in memory. The writer finalizes and hashes its
temporary output with bounded reads; short or overlong frame coverage
cannot publish an exact-mode file. A supplied digest is compared before
publication, and context exit without finish cleans up the scratch file.

Publication semantics match the existing packet writer:
overwrite=False is an atomic hard-link create-if-absent operation and
fails closed on filesystems where hard links are unsupported (including
typical exFAT volumes). Use an appropriate target filesystem for create
without replacement. overwrite=True is explicit permission to replace a
regular local filename and uses the existing same-directory atomic rename.
Keep destination directories developer-controlled. No new fallback, cloud
upload, system install, format sniffing, file-input decoding, or claimed
RF64/large-file support is added.

The independent no-dependency Float32 header oracle can be run with
python tests/test_wave_float_layout_oracle.py. Native writer and failure
paths are exercised by tests/test_exact_wav_stream_writer.py when an
approved test lane is available.
