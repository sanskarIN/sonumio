# v0.0.4 source-only target: 10 December 2026

This is a release checklist, not an announcement or approval to publish.
The latest public baseline at planning time is v0.0.3. Do not present the
version bump as evidence of new features or a passing release candidate.

## Sequence

1. **8 December: pick the scope.** Diff against the published v0.0.3 tag.
   Include only code actually integrated into the intended candidate. Keep
   experimental work out if its dependency stack is open, incompatible, or
   missing applicable verification. Review source licensing and contributors'
   disclosure requirements; do not bundle third-party assets implicitly.
2. **9 December: freeze a commit.** Record the full candidate SHA, base and
   included changes. Python package metadata, the CLI/runtime version, and
   private web metadata must all report `0.0.4`. Retest if the tree changes.
3. **10 December: approve or defer.** Record outcomes below from the exact
   intended tag commit. Hold if any applicable gate is failed, skipped,
   pending, or only verified on a different SHA. Obtain owner approval for
   that commit before creating any tag or release.

## Evidence to record

| Gate | Evidence for the exact candidate |
| --- | --- |
| Commit and scope | Full SHA, reviewed comparison with v0.0.3, integrated changes only |
| Source and installed CLI | Source gate audits both ZIP and tar.gz, installs each in a fresh virtual environment, and exercises the packaged CLI |
| Linux and Windows | Required hosted source-release matrix is green: Ubuntu 24.04 with Python 3.11 and 3.13, Windows 2022 with Python 3.12 |
| Python, DSP, and research | Relevant exact-SHA hosted tests and installed PCM fixture checks; report explicit limitations |
| Experimental web client | Node 24 web checks and production build; note the missing dependency lockfile if still absent |
| Listening and browser | Manually check representative appropriately licensed inputs; do not substitute CI for listening or UI review |
| Distribution | GitHub automatic source archives only; no attached binary, wheel, installer, dataset, generated audio, checkpoint, or model weights |
| Approval | Owner confirms this full commit and source-only scope; no tag or publish action before then |

Run from the clean and committed candidate with test dependencies installed
and Node 24 available for applicable web checks:

```bash
python scripts/production_candidate_gate.py --expected-commit <full-sha> --expected-version 0.0.4 --run
python scripts/source_release_gate.py --expected-version 0.0.4 --smoke
```

The local result supplements hosted checks; it does not establish Windows,
manual listening, desktop audio-device, or model-quality validation.

## Draft release notes

- **Title:** Sonumio v0.0.4 (source-only pre-release)
- **Tested commit:** `<full SHA after integration and verification>`
- **What's changed since v0.0.3:** `<list only verified, integrated changes>`
- **Verification and known limitations:** `<exact check URLs and limitations>`
- **Distribution:** GitHub source archives only; Python 3.11 or newer.
  Node 24/npm is used to verify the experimental web client. No trained
  Sonumio-1 weights are included. Experimental procedural DSP generation
  is not a trained original audio model.

Leave this as a draft until every required gate and owner approval is recorded.
