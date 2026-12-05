# v0.0.4: installed CLI stereo integration qualification

This gate complements full repository tests and the source-only archive
smoke by executing the **actual installed Python console scripts**, not
only functions imported by pytest. It is not human audio acceptance.

Run after a non-editable installation with `python -m pip install .`.
The default frame count is 98,304 (2.048 seconds) and is tested by CI
without an explicit `--frames` argument:

```sh
python scripts/v004_stereo_qualification.py --frames 98304 --pcm-bits 8
python scripts/v004_stereo_qualification.py --frames 98304 --pcm-bits 16
python scripts/v004_stereo_qualification.py --frames 98304 --pcm-bits 24
python scripts/v004_stereo_qualification.py --frames 98304 --pcm-bits 32
```

The GitHub Actions workflow builds and installs Sonumio as a **non-editable
wheel** from the checkout, not from editable import paths. It tests Ubuntu
Python 3.11/3.13 and Windows Python 3.12 across all four supported integer
PCM bit depths: unsigned 8-bit RIFF transport and signed 16/24/32-bit PCM.

The programme synthesizes **two original, rights-unencumbered**
integer-PCM stereo WAV fixtures using the standard library inside an
auto-cleaned temporary directory, without checking audio files into Git.

- Clean left/right identity: whole, tail, timeline and joint reports
  must pass with the optional numerical gates enabled.
- Faulty stereo: a 256-frame full inversion at 25% of programme length
  and a 128-frame inversion ending at EOF. Timeline must detect the
  mid-programme fault and tail temporal blocks the EOF fault.
- Run four installed CLI commands with the *same full-file trusted digest*
  and compare all three standalone reports byte-for-byte as parsed JSON
  against the nested single-pass joint report.
- For the faulty source, all four commands must fail closed with
  status 2 and **no stdout JSON** when given a wrong SHA-256 pin.
- Check expected exit codes, source hashes and frame counts, bounded
  timeline window count, reported flags and numerical findings.
- Observe (but do not assert) command durations: subprocess startup
  costs and CI hardware are not sufficient for a speedup claim.

The output is a single bounded JSON record with the reproducible
synthetic configuration, observed durations, flags and the explicit
`qualification: synthetic_engineering_only` status.

**No independent production listening, actual user-mix mastering quality,
recording-rights determination, certified true peak or AI generation model
quality is verified.** This test does not merge any pull request, bump
package version 0.0.3 or authorize v0.0.4 release. Review the entire
stack (#165 → #166 → #167 → #168), validate musical audio manually and
secure release approval separately.
