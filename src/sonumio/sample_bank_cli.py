"""Single installed command family for the offline sample-bank workflow.

The delegated parsers remain the sole owners of their argument contracts.
Lazy imports keep unrelated top-level CLI help and model commands free of
sample-bank-specific initialization.
"""
from __future__ import annotations

import argparse
from importlib import import_module
import sys

_COMMANDS = {
    "prepare": ("sample_bank_prepare_cli", "Capture WAVs and build a pinned project"),
    "schedule": ("sample_bank_sequence_cli", "Compile an arrangement's declared clock"),
    "project": ("sample_bank_project_cli", "Inspect, render or replay a pinned project"),
    "archive": ("sample_bank_archive_cli", "Create or verify a complete project ZIP"),
    "edit": ("sample_bank_edit_cli", "Preview digest-guarded project edits"),
    "collaborate": ("sample_bank_collaboration_cli", "Compare or merge project declarations"),
    "stems": ("sample_bank_stem_archive_cli", "Export or verify separate source stems"),
    "mix": ("sample_bank_mixer_cli", "Template, inspect, render or verify a remix"),
    "mix-edit": ("sample_bank_mix_edit_cli", "Apply mixer edits or tick automation"),
    "mix-analysis": ("sample_bank_mix_analysis_cli", "Measure sample-domain remix quality"),
    "mix-batch": ("sample_bank_mix_batch_cli", "Create or replay alternate-mix batches"),
    "mix-collaborate": ("sample_bank_mix_collaboration_cli", "Compare or merge mixer declarations"),
}


def main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="sonumio sample-bank", description="Local, source-pinned sample-bank tools",
        epilog="Run sonumio sample-bank COMMAND --help for command-specific options.",
    )
    parser.add_argument("command", choices=tuple(_COMMANDS), help="Workflow stage")
    if not values or values[0] in ("-h", "--help"):
        parser.print_help()
        print("\nCommands:")
        for name, (_, description) in _COMMANDS.items():
            print(f"  {name:17} {description}")
        return 0 if values else 2
    command = parser.parse_args(values[:1]).command
    module = import_module(f".audio_core.{_COMMANDS[command][0]}", package=__package__)
    return module.main(values[1:])


if __name__ == "__main__":
    raise SystemExit(main())
