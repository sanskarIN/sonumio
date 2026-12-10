# Sonumio v0.0.4 combined integration qualification — 2026-12-02

**State: draft integration verification, not an authorized release.**

This branch joins previously independently checked audio/DSP PRs into one
candidate tree for running cross-feature CI. It does not change v0.0.3 package
version, merge into protected main, or publish a release.

## Audited source commits

- PR #153, optional finite-sinc quality gates: `80374f29237ba9bb1b06c5ef3fa7ad5d5e6a78f1`
- PR #154, sample-bank sequencing compatibility: `2b2532227fc7b19eeb42e4e31cdff322549b46bb`
- PR #155–162, K-weighted loudness through stereo comparison: `4b228342cddd83341a6938332af29102e2bd10aa`
- PR #164, spectral stereo mono-fold cancellation: `f6be8619fbec2cd04721eaa996624db2f2080fa3`

PR #154 carries previously written code from PR #151. Do **not** count those
lines as new work today. PR #163 was a duplicate of #162 and closed without
merging; avoid counting it twice.

## Conflict resolution

- `src/sonumio/cli.py` starts from PR #154's sample-bank command and applies
  the four exact anchored hunks of PR #153's finite-sinc WAV options.
- `pyproject.toml` starts from the PR #162 application/script manifest and
  adds PR #154's sample-bank entrypoint and PR #164's spectral stereo entrypoint.
- The integrated sample-bank `Arrangement` modules remain independent of the
  already-released `SequencePlan` module.
- All other changed files are imported byte-for-byte from the audited source
  commits, without rewriting their contents.
- The source-only v0.0.3 package version remains unchanged.

## Go/no-go conditions

1. All GitHub Python 3.11/3.12/3.13 tests pass for this **combined** commit.
2. Independent Ubuntu/Windows audio-core tests, source-only build gate and
   WAV/stems workflows pass on the combined commit.
3. CPU research suite completes successfully, not cancelled.
4. `tests/test_v004_combined_integration.py` verifies shared CLI and entrypoints.
5. Review source hashes, sample-bank behavior, SHA-provenance and numerical gates.
6. Do a real Windows install / smoke of the integrated tools before pre-release.
7. Confirm no model weights/assets are implied by a source-only release.
8. Only then decide whether to merge this integration candidate, and handle
   superseded component PRs without duplicate commits.
9. Update release version/notes and classify pre-release asset scope separately;
   do not publish v0.0.4 before all release readiness conditions are met.

Scientific limits: finite-sinc peak estimation is not a certified BS.1770
true-peak meter. Numerical correlation, mono retention, integrated LKFS and
LRA are not substitutes for listening tests or recording rights verification.
