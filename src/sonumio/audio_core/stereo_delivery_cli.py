"""SHA-verified stereo numerical audit CLI; emits JSON only after validation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from .delivery_audit_cli import read_strict_policy_file
from .stereo_delivery import (
    StereoDeliveryPolicy,inspect_verified_stereo,parse_stereo_policy,
)
from .stereo_delivery_batch import inspect_stereo_batch
from .delivery_report_html_cli import read_ordinary_report
from .errors import AudioContractError


def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='Stereo WAV or pinned batch manifest')
    parser.add_argument('--batch',action='store_true',help='Input is a strict stereo batch manifest')
    parser.add_argument('--expected-sha256',help='Full WAV SHA256 for single-file audit')
    parser.add_argument('--policy',type=Path,help='Optional versioned stereo numeric policy')
    parser.add_argument('--expected-policy-sha256',help='Raw JSON policy SHA256')
    parser.add_argument('--packet-frames',type=int,default=8192)
    parser.add_argument('--fail-on-findings',action='store_true')
    args=parser.parse_args(argv)
    try:
        if args.batch:
            if any(x is not None for x in (args.expected_sha256,args.policy,args.expected_policy_sha256)):
                raise AudioContractError('Stereo batch has an embedded policy and per-WAV digests')
            report=inspect_stereo_batch(args.input,packet_frames=args.packet_frames)
        else:
            if args.expected_policy_sha256 is not None and args.policy is None:
                raise AudioContractError('Pinned policy digest requires a policy path')
            if args.policy is None:
                policy=StereoDeliveryPolicy()
            else:
                # Ordinary-file bounded read, then enforce the caller's raw SHA pin.
                raw=read_ordinary_report(args.policy)
                if args.expected_policy_sha256 is not None and sha256(raw).hexdigest()!=args.expected_policy_sha256:
                    raise AudioContractError('Stereo raw policy SHA256 mismatch')
                policy=parse_stereo_policy(raw)
            report=inspect_verified_stereo(args.input,policy,packet_frames=args.packet_frames,
                                          expected_sha256=args.expected_sha256)
        payload=json.dumps(report.as_dict(),sort_keys=True,allow_nan=False)
    except (OSError,ValueError,TypeError,RuntimeError) as exc:
        print(f'Sonumio verified stereo: {exc}',file=sys.stderr)
        return 2
    print(payload)
    return 1 if args.fail_on_findings and not report.passed else 0


if __name__=='__main__':
    raise SystemExit(main())
