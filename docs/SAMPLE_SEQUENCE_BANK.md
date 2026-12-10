# Exact-clock sample arrangements and sample banks

These opt-in development modules extend the existing non-destructive PCM
sampler. They are local, offline DSP utilities, not a trained model, real-time
DAW, MIDI importer, pitch-preserving stretcher, or license-verification system.
No new dependency or network service is required. The installed command family
is available as `sonumio sample-bank` or `sonumio-sample-bank`.

## Compile a pattern arrangement

From a source checkout with the package installed, run:

```sh
python -m sonumio.audio_core.sample_bank_sequence_cli examples/sample_bank_sequence_plan.json --sample-rate 8000 --source-channels 1 --slice-frames 400,300
```

The command writes a JSON schedule receipt to stdout. `--expected-sha256`
checks the raw plan bytes; `--expected-schedule-sha256` checks the resolved
schedule. The plan itself is canonicalized separately, so whitespace changes
alter the raw file digest but not the canonical arrangement digest. A plan
file must be an ordinary local file, no larger than 2 MiB. Metadata checks
catch common file changes, but are not forensic snapshot guarantees.

The CLI accepts **declared** slice lengths: it does not read or verify any
source audio and does not render PCM. Use `render_arrangement` or `render_bank`
for actual audio processing.

## Clock and deterministic playback

- `TempoMap` uses integer microseconds per quarter note and exact rational
  elapsed time across tempo changes. Absolute time rounds to the nearest
  sample frame (half up), avoiding cumulative rounding drift.
- `Pattern` defines half-open tick regions, steps, and optional odd-grid
  swing. Ratchet runs must remain within the pattern.
- `Placement` repeats a pattern at a declared tick and optionally applies a
  gain or mute. Muted and zero-probability steps still count towards expansion
  validation. Each step/repetition uses a SHA-256-derived probability decision
  keyed by seed, placement, pattern and step ID. The decision covers all
  ratchets in the run.
- `tail_frames` extends the final output explicitly. A voice extending past
  output is rejected, never silently truncated.
- Steps are sorted by output frame, exact tick and stable IDs before mixing.
  Rearranging JSON object lists does not change canonical plan identity or the
  scheduled event order. Changing IDs can change stochastic playback.
- The compiler rejects missing slices, unsupported pan/downmix, too many
  triggers/voices, and excessive duration/work before PCM allocation.

## Render actual PCM

```python
from pathlib import Path
import numpy as np
from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.sample_slicer import SampleSlice
from sonumio.audio_core.sample_bank_sequence_io import parse_arrangement
from sonumio.audio_core.sample_bank_sequence_render import RenderPins, render_arrangement

plan = parse_arrangement(Path("examples/sample_bank_sequence_plan.json").read_bytes())
t = np.arange(700, dtype=np.float64) / 8000
pcm = make_buffer((0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), 8000)
slices = (SampleSlice(0, 400, "first"), SampleSlice(400, 700, "second"))
result = render_arrangement(pcm, slices, plan)
receipt = result.receipt()
replay = render_arrangement(pcm, slices, plan, pins=RenderPins(
    source_pcm=receipt["source"]["source_pcm_sha256"],
    slices=receipt["source_binding_sha256"],
    arrangement=receipt["arrangement_sha256"],
    schedule=receipt["schedule_sha256"],
    output_pcm=receipt["output_pcm_sha256"],
))
```

The decoded PCM SHA-256 uses the existing audio-core hash. The source binding
also covers channel labels and ordered slice geometry; identical slice lengths
at different offsets have different bindings. The output digest is decoded
float32 PCM, not WAV file bytes. Exact replay is expected only for the same
numerical environment and inputs. The API returns immutable audio, never
publishes or overwrites files, and does not imply signed identity or rights.

## Multi-source bank

```python
from sonumio.audio_core.sample_bank import BankSource, BankSlice, SampleBank, render_bank

first = make_buffer(np.full(400, 0.1, dtype=np.float32), 8000)
second = make_buffer(np.full(300, 0.2, dtype=np.float32), 8000)
bank = SampleBank(
    (BankSource("first", first), BankSource("second", second, gain=0.75)),
    (BankSlice("first", SampleSlice(0, 400)),
     BankSlice("second", SampleSlice(0, 300))),
)
result = render_bank(bank, plan)
```

All sources share one sample rate. The ordered bank slots correspond to the
same zero-based slice indices in the arrangement. Stereo sources must have
standard L/R topology; no implicit downmix or stereo pan remapping is allowed.
Mono sources may be panned to stereo. Each source can be independently pinned
by its decoded PCM SHA-256. `BankRenderPins` can bind the whole bank, plan,
source-aware schedule and final PCM. The bank's `schedule.clock` is the shared
symbolic compiler result; `schedule.as_dict()` represents actual per-slot
source topology rather than the compiler's internal compatibility mode.

Each active source is rendered with the existing sampler into float32. Source
mixes accumulate in float64 in stable source-ID order, followed by one final
float32 conversion. A multi-source bank is **not** claimed to be bit-identical
to a hypothetical one-pass global float64 renderer. No normalization or
clipping is performed; downstream mastering/export must handle overrange PCM.
The bank bounds aggregate source PCM to 24 MiB, output PCM to 8 MiB, source
count to 16, and full-timeline mix/event work to 24 million sample operations
under its accounting model. These are preflight budgets, not a hard process
RSS guarantee; temporary NumPy allocations and Python objects also consume
memory.

## Immutable editing

`sample_bank_sequence_edit` supports placement move/copy/delete, detach, step
insert/replace/delete, quantization, rotation, clip splitting, tempo editing,
and a bounded immutable undo/redo history with stale-base digest checks.
Invalid geometry fails transactionally. Quantization can reject a step that
would cross the pattern boundary rather than moving it implicitly. Splitting
or detaching changes IDs and may change probability decisions.

## Verification

Run the targeted tests from a complete checkout:

```sh
python -m pytest -q tests/test_audio_core_sample_bank_sequence.py tests/test_audio_core_sample_bank_sequence_edit.py tests/test_audio_core_sample_bank_sequence_cli.py tests/test_audio_core_sample_bank_sequence_render.py tests/test_audio_core_sample_bank.py
python -m pytest -q
```

The source-only feature is additive. Full repository CI is required before
release or merge. No generated audio or model weights are included.

## Installed offline workflow

Use an arrangement document, two locally authorized canonical PCM WAVs
sharing one sample rate, and explicit half-open slice coordinates. These
commands use the existing example arrangement; the two source files must
contain at least 400 and 300 frames respectively. Replace their names with
your actual files.

```sh
sonumio sample-bank prepare examples/sample_bank_sequence_plan.json --source first=first.wav --source second=second.wav --slice first:0:400 --slice second:0:300 --output-json project.json
sonumio sample-bank project inspect project.json --source first=first.wav --source second=second.wav
sonumio sample-bank project render project.json mix.wav --source first=first.wav --source second=second.wav
sonumio sample-bank project verify project.json mix.wav --source first=first.wav --source second=second.wav
sonumio sample-bank archive create project.json project.zip --source first=first.wav --source second=second.wav
sonumio sample-bank archive verify project.zip
sonumio sample-bank stems create project.json stems.zip --source first=first.wav --source second=second.wav
sonumio sample-bank mix template stems.zip --output-json remix.json
sonumio sample-bank mix render remix.json stems.zip remix.wav
sonumio sample-bank mix-analysis remix.json stems.zip
```

The `--output-json` option atomically publishes a UTF-8 document and emits
a checksum receipt instead of the document on stdout. It supports an
optional `--expected-output-sha256` pin, explicit `--overwrite` and
`--create-parent`. Input paths and hard-link aliases cannot be overwritten.
This avoids shell redirection encoding issues on Windows PowerShell 5.1
and the risk of the shell truncating inputs before validation. The same
options are available for project edits, mixer edits, mixer automation,
and project/mixer collaboration. A conflicted merge never publishes a
partial output. Without `--output-json`, the tools retain their original
stdout JSON behavior.

Preparation verifies both encoded WAV bytes and decoded PCM, derives the
common rate from actual source geometry, and compiles the schedule without
rendering. It never serializes source filesystem paths. Pass
`--expected-source ID=SHA256` to require a trusted WAV digest,
`--gain ID=VALUE` for an explicit source gain, and
`--receipt` to emit inspection evidence instead of project JSON.

A complete project ZIP contains source audio, project and mix; its replay
checks the actual sources. A stem ZIP contains quantized rendered stems
and master, but does not include the original source library. Its structural
verification is distinct from original source replay. A remix reads decoded
stems rather than unquantized originals and may differ from the archived
master even with unity sends. Mix analysis measures sample-domain peak,
RMS and coherence, not perceptual loudness or true peak.

Run `sonumio sample-bank --help` to see the remaining project and mixer edit,
collaboration, musical-time automation and alternate-mix batch commands.
The source release gate exercises an end-to-end workflow from clean
non-editable source installations using an independent integer PCM oracle.
No generated WAV or ZIP files are included in the committed source.
