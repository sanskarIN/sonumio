# Original polyphonic listening and delivery checks

Private preparation against reconciled Sonumio v0.0.5 source tree
`21935c65`. This script uses only Python's standard library. Its source
does not modify the Sonumio package or include recordings, sampled
instruments, stock MIDI, or existing compositions. All notes below are
short original diagnostic motifs, not a collection of songs.

## Prepare or replay

From the repository root, to emit score JSON and the expected metadata
without running Sonumio:

```powershell
py -3 scripts/qualify_polyphonic_listening.py E:/Sonumio-review-plan --mode all --plan-only
```

Once a release engineer has verified the exact package separately,
pick one mode at a time using the actual installed CLI:

```powershell
py -3 scripts/qualify_polyphonic_listening.py E:/Sonumio-review-fm --mode fm --cli C:/path/to/venv/Scripts/sonumio-instrument.exe
```

The output directory must be new. If the target filesystem cannot do
atomic no-clobber publication (notably the streaming PCM24 path on
exFAT), use a **fresh NTFS output directory** for qualification. The
script never retries with overwrite. The installed launcher digest in
the run manifest identifies the launcher, **not** package source.
Verify package/CI provenance separately for the particular wheel. A
run is complete only if `complete.json` exists; failure's partial
workspace is kept for review and must not be reused as a passing run.

## Expected source-derived acceptance

A/B are stereo 24 kHz signed PCM24, `clipping=0`, independent decoded
peak ≤0.95 and non-silent, with RIFF extents, exact score/WAV SHA-256
and canonical format verified from bytes. Unless specified, each file
contains **12,000 frames**, exactly **0.5 s**. Each installed subprocess
has a 30 s timeout and is launched sequentially. Per-child wall time
includes startup and publication; it is not DSP-only time or a
claim of real-time capacity.

| Mode | A | B | Listen for |
| --- | --- | --- | --- |
| sustain | Initial note held | Only first note releases early | The held note remains in A, is gone before the 7,900–8,350 frame window in B; no click at release. This is score note-gating, not MIDI CC64. |
| fm | Pure carrier, index 0 | Same notes, index 2.25 | Added harmonic color, not a changed rhythm; note attacks should have no obvious digital clicks. |
| filter | Saw into 190 Hz filter | Same saw and notes into 1,750 Hz filter | Increased upper bite without a major volume spike or unstable ringing. |
| reverb | Same scoring, dry | Wet bus and 24,000 reserved tail frames (36,000 total, 1.5 s) | Brief stereo bloom and a clean fade; check tail against quiet-room playback, not clipping stats. |
| compressor | Same two voices, dry | Same notes after a soft-knee score bus with no makeup gain | A calmer overlap and no obvious attack or release pumping. |
| pcm24 | Original WAV exit path | Explicit streaming PCM24 at another block size | No expected audible difference. WAV digests must match exactly; this is a byte parity check, not evidence of Float32 or PCM16 quality. |

The intentionally different render block sizes (701/199 frames)
exercise non-aligned packet boundaries. For the differently voiced
pairs, a digest change alone proves difference, not that the intended
spectral change is correct. Have a listener mark each mode
**pass / fail / not reviewed**, name headphone/speaker and player,
and note the first affected time and what was heard. Keep playback
gain fixed within each pair; avoid normalizing one clip independently.
No listening, timing or package claims can be made from `--plan-only`.
