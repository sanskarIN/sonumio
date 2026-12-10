"""Generate a fully local, escaped Sonumio QA HTML report from pinned JSON.

The supplied JSON digest must be trusted independently. This command never
re-opens the original WAV, and never claims that HTML generation proves audio
source identity. Redirect stdout to an .html file after a successful command.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import stat
import sys

from .delivery_report_html import (
    MAX_JSON_BYTES, ReportHtmlError, render_pinned_report_json,
)


def read_ordinary_report(path: str | Path)->bytes:
    source=Path(path)
    try:
        before=source.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise ReportHtmlError("Report JSON must be an ordinary local file")
        fd=os.open(source,os.O_RDONLY | getattr(os,"O_BINARY",0) |
                   getattr(os,"O_NOFOLLOW",0))
        with os.fdopen(fd,"rb") as fp:
            after=os.fstat(fp.fileno())
            if not stat.S_ISREG(after.st_mode) or (before.st_dev,before.st_ino)!=(after.st_dev,after.st_ino):
                raise ReportHtmlError("Report JSON changed during open")
            raw=fp.read(MAX_JSON_BYTES+1)
    except (OSError,ValueError) as exc:
        raise ReportHtmlError("Cannot read ordinary report JSON") from exc
    if not 1<=len(raw)<=MAX_JSON_BYTES:
        raise ReportHtmlError("QA report JSON exceeds byte budget")
    return raw


def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="Local Sonumio JSON report")
    parser.add_argument("--expected-report-sha256",required=True,
                        help="Trusted SHA256 over complete JSON file bytes")
    args=parser.parse_args(argv)
    try:
        raw=read_ordinary_report(args.input)
        page=render_pinned_report_json(raw,expected_sha256=args.expected_report_sha256)
        # Render the full page and all escaped fields before writing any stdout.
        print(page)
    except (OSError,ValueError,TypeError,RuntimeError) as exc:
        print(f"Sonumio offline QA HTML: {exc}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
