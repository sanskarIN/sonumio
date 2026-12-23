# Standalone bounded stereo reverb

This is an offline Python building block, not a new MIDI or score CLI
effect. It uses channel-first stereo arrays, keeps left and right
histories separate, and decorrelates a mono-derived stereo input through
different delay lengths. It does not synthesize stereo from an input that
has only one channel; duplicate the mono input explicitly if that is the
desired upstream policy.

Use `StereoReverb(StereoReverbConfig(sample_rate=48000, wet=0.25))` once
per logical stream. Call `process(block)` with float32/float64 samples
shaped `(2, frames)` in the interval [-1, 1]. Output is owned float64,
the input is unchanged, and changing valid block boundaries must not
change the PCM. The dry component is instantaneous. At wet zero, passing
audio through does not allocate delay state. No automatic mix, clipping,
normalization, or real-time scheduling is performed.

The wet response combines one through eight parallel damped combs per
channel and up to four serial all-pass diffusers. Each comb's decay
coefficient comes from its actual integer delay and the low-frequency RT60.
Damping is a per-feedback one-pole weight; it changes high-frequency decay
but is not a frequency in Hz. All-pass coefficients remain below unity, and
a fixed induced-gain bound protects full-scale inputs. This conservative
normalization is a design choice, not dynamic gain control or a claim of
matching the loudness of studio effects.

If an upstream API needs the tail, iterate
`drain(max_frames, block_frames=1024, threshold=0.0001)`. Tail samples
count against the caller's explicit budget. At the end, call
`remaining_tail_peak_bound()`: a value at or below the threshold says
all omitted samples are below it; otherwise the caller stopped before the
bound had decayed. Never silently label budget-limited tails complete.
`reset()` discards all history. The processor is not thread-safe.

The analytic tests check signed taps, feedback decay, channel separation,
phase-diffuser timing, peak bounds, exact partition identity, empty/invalid
input and state behavior. The demo produces an original synthetic comparison
with dry and processed left/right output and machine-readable geometry and
peak receipts. Those are engineering checks, not independent listening,
real-time or release qualification.

## Relationship to the existing room effect

The existing sample-mixer RoomInsert/RoomState implements a different,
four-line feedback delay network. It remains unchanged and wired where
it was before. This standalone insert trades a general feedback matrix
for a nominal low-frequency RT60 per comb, diffusion, a strict
full-scale input/output bound and a conservative live tail stop.

From a configured Sonumio environment, run the original comparison with
python examples/bounded_stereo_reverb_demo.py <fresh-output-directory>.
Both output files contain the same original dry phrase and aligned
length. The processed version uses the stereo insert, which supplies
separate decay histories. Check the receipt for the tail threshold and
whether the allowed budget finished it.
