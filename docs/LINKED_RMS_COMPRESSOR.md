# Standalone linked RMS compressor

Sonumio already has whole-buffer soft-knee dynamics, a streaming
peak-detector mixer insert, and separate sample-peak limiters. The
linked RMS compressor fills a different gap: causal **power**
integration over contiguous blocks with stereo linking and a gain
trace. The scalar compressor shares the existing offline compressor's
soft-knee gain law. The old effect and mixer/voice routing do not
select this primitive automatically.

```python
from sonumio.audio_core.linked_rms_compressor import LinkedRmsCompressor, LinkedRmsSettings

settings = LinkedRmsSettings(
    threshold_dbfs=-18, ratio=4, knee_db=6,
    attack_seconds=0.01, release_seconds=0.12,
)
compressor = LinkedRmsCompressor(48000, 2, settings)
block = compressor.process(((0.75, -0.35), (0.68, -0.29)), start_frame=0)
print(block.samples, block.gains, block.peak_gain_reduction_db)
```

Input is a bounded frame-major tuple of mono/stereo tuples with finite
samples in [-1,1]. An invalid block, clock gap, shape or control is
rejected before updating the detector. The whole block returns immutable
normalized output and one shared linear attenuation per frame. A
no-amplification policy means there is no automatic makeup,
normalization or clipping. The signal and gain are causal: neither
true-peak limiting nor LUFS loudness is promised.

At each frame the instantaneous linked power is the average of squared
channel amplitudes; duplicated mono does not acquire a stereo boost.
An attack or release one-pole time constant smooths this power before
conversion to dBFS. The shared hard/soft knee law applies an identical
scalar gain to both channels. With nonzero attack it can let an early
transient through; use the separate limiter where required.

An explicit bypass passes normalized samples unchanged and keeps the
detector warm; the bypass switch itself is not crossfaded. Reset clears
state. When supplied, start_frame must equal the next output frame.
Supported clocks are integer 8–192 kHz, maximum 120 s, blocks up to
16,384 frames. This Python primitive does not change CLI, JSON effect
routing, renderer defaults, or release artifacts.
