"""Run the verified frame-domain clip workstation on a local origin."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .sample_studio_server import (
    ASSETS, LocalStudioApplication, StudioServerError, load_studio_assets,
)
from .sample_clip_studio_api import PREFIX


def create_local_clip_studio(directory, *, api=None):
    assets = load_studio_assets(directory)
    if api is None:
        from .sample_clip_studio_api import create_studio_app
        api = create_studio_app()
    return LocalStudioApplication(api, assets, api_prefix=PREFIX)


def default_studio_directory():
    return Path(__file__).resolve().parents[3] / "web" / "clip-studio"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sonumio-clip-studio", description=__doc__)
    parser.add_argument("--studio-dir", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--ipv6", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    root = default_studio_directory() if args.studio_dir is None else args.studio_dir
    try:
        if args.check:
            assets = load_studio_assets(root)
            print(f"Validated {len(assets)} local clip studio assets")
            return 0
        app = create_local_clip_studio(root)
    except (StudioServerError, ImportError) as exc:
        print(f"Clip studio startup failed: {exc}", file=sys.stderr)
        return 2
    import uvicorn
    host = "::1" if args.ipv6 else "127.0.0.1"
    address = "[::1]" if args.ipv6 else host
    print(f"Sonumio clip studio: http://{address}:{args.port}/")
    uvicorn.run(app, host=host, port=args.port, proxy_headers=False,
                workers=1, limit_concurrency=16, timeout_keep_alive=5, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
