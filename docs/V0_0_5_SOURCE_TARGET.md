# Sonumio v0.0.5 source-only pre-release candidate

**Alternate private draft. Not approved for publication.** This
candidate does not replace the frozen narrower v0.0.5 tree
`b5f89a9af15e5f4d4945f05baa7cb410d6c7192b`. It reconciles the optional
engine successor `3d25e024a50d75322ab4fcce384799896f4efa26` with the
same software version metadata and existing source-integrity gates.
Compare the final exact adopted commit with the public v0.0.4 tag
before approving any release. Only one scope may use the available
v0.0.5 tag.

## Proposed alternate release notes

- Offline deterministic synthesis on a fixed runtime, with up to 64
  active voices and bounded steal tails. No realtime guarantee.
- Alongside four original additive presets, adds `fm_keys`, the
  inharmonic `bell`, `sub_bass` with a causal low-pass, and `string`
  with an approximate fixed-delay physical feedback model. These are
  procedural sounds, not measured acoustic replicas or trained models.
- `sonumio-instrument synthesize-midi` renders format 0/1 PPQ with
  tempo, velocity, and closed binary CC64 sustain per channel into mono
  or stereo PCM24 WAV at 24, 44.1, 48, or 96 kHz. Choose one explicit
  preset from all eight; program changes, other controllers including
  pitch bend, unsupported port routing, SysEx and channel-10 percussion
  stay unsupported. Missing pedal-up with deferred notes is rejected.
  The separate sample-instrument MIDI path is unchanged.
- JSON scores may specify one bounded shared feedback delay. The MIDI
  command does not expose this bus. No broad routing or plugins.
- Includes original source score examples and a listening-review
  generator. See [procedural polyphonic rendering](POLYPHONIC_SYNTHESIS.md)
  for scope and limits. No installer, wheel, audio recordings, trained
  model, weights or dataset would be published with this source-only
  proposal.

## Evidence and release hold

Private Linux source checks exist for the optional layers and their
block-partition behavior. These are not qualification of this exact
alternate's final installed artifacts. Keep the previous note-only
sine/tempo gate, plus a positive closed CC64/retrigger bell replay and
specific malformed, unsupported-CC and unresolved-pedal negatives.
The original FM and one-frame legacy timing limits still apply. Neither
candidate inherits release approval or Windows/listening evidence from
the other.

Before tagging the final commit:

1. Record the exact commit and tree. Confirm package, runtime, CLI, API and
   private web metadata all say `0.0.5`. Keep the numeric software version
   separate from score, analysis and model identities; do not migrate formats
   solely for this bump.
2. Re-run the clean-checkout production candidate gate and the existing
   source gate on that commit. Both ZIP and tar.gz must match the Git tree
   and pass clean installs and installed CLI smoke. Require the exact
   commit's hosted Ubuntu/Python 3.11 and 3.13 and Windows/Python 3.12
   source-release matrix, relevant Python/DSP/research and web checks.
3. Re-run the unchanged Windows installed FM and one-frame legacy gates on a
   suitably idle host. Review exact-candidate MIDI, export, compatibility,
   resource limits, numerical/performance and malformed-input results.
   Record no result for unrun checks. A pass on a private 0.0.4-versioned
   build is not exact-version production validation.
4. Independently listen to the original comparison pack and complete
   applicable web/browser checks. Record coverage and limitations instead of
   treating signal metrics as a listening verdict. The private web package
   has no checked-in dependency lockfile; record resolved versions.
5. Obtain owner approval for the exact final commit and source-only scope.
   Only then use the GitHub pre-release flag and its automatic source
   archives for the unused `v0.0.5` tag. Do not attach qualification
   wheels, audio evidence or other generated artifacts.

From a clean candidate checkout with the proposed release already installed
in an isolated environment and Node 24 available:

```text
python scripts/production_candidate_gate.py --expected-commit <full-sha> --expected-version 0.0.5 --run
python scripts/source_release_gate.py --expected-version 0.0.5 --smoke
```
