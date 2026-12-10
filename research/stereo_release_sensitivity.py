"""Independent reproducible stereo regression research oracle (synthetic only).

This script deliberately does not import Sonumio or read actual WAVs. It
implements centered correlation, equal-mix RMS retention and level balance
from direct NumPy vector mathematics, providing a separate reference for the
source-verified stereo release-comparison policy.

Run: python research/stereo_release_sensitivity.py
No media are written; stdout contains strict canonical JSON.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite, log10, sqrt

import numpy as np

RATE = 48_000
FRAMES = 48_000
SEED = 20261202


@dataclass(frozen=True)
class StereoReference:
    centered_correlation: float | None
    equal_mix_retention: float | None
    channel_imbalance_db: float | None
    channel_dc_difference: float
    minimum_channel_rms: float
    left_rms: float
    right_rms: float


def reference_stereo_metrics(channels: np.ndarray) -> StereoReference:
    """Compute independent, nonstreaming statistics on a 2xN finite array."""
    if (type(channels) is not np.ndarray or channels.ndim != 2 or
        channels.shape[0] != 2 or channels.shape[1] < 2 or
        not np.isfinite(channels).all()):
        raise ValueError("Expected nonempty finite two-channel numeric samples")
    x,y = channels.astype(np.float64,copy=False)
    mx,my = float(np.mean(x)), float(np.mean(y))
    left, right = float(np.sqrt(np.mean(x*x))),float(np.sqrt(np.mean(y*y)))
    cov = float(np.mean((x-mx)*(y-my)))
    vx, vy = float(np.mean((x-mx)**2)), float(np.mean((y-my)**2))
    corr = (min(1.,max(-1.,cov/sqrt(vx*vy))) if vx>0 and vy>0 else None)
    reference = sqrt((left*left+right*right)/2)
    mono=float(np.sqrt(np.mean(((x+y)*.5)**2)))
    retention=min(1.,mono/reference) if reference>0 else None
    imbalance=abs(20*log10(left/right)) if left>0 and right>0 else (
        0. if left==right==0 else None)
    return StereoReference(corr,retention,imbalance,abs(mx-my),
                           min(left,right),left,right)


def reference_comparison(before: StereoReference,after: StereoReference) -> dict:
    """An independent scalar oracle for the signed change definitions."""
    def delta(k: str):
        a,b=getattr(before,k),getattr(after,k)
        return None if a is None or b is None else b-a
    def ratio(k: str):
        a,b=getattr(before,k),getattr(after,k)
        return None if not a or not b else 20*log10(b/a)
    def balance(row: StereoReference):
        return None if not row.left_rms or not row.right_rms else 20*log10(row.right_rms/row.left_rms)
    b0,b1=balance(before),balance(after)
    correlation=delta('centered_correlation')
    fold=delta('equal_mix_retention')
    minlevel=ratio('minimum_channel_rms')
    return {
        'correlation_change':correlation,
        'correlation_drop':-correlation if correlation is not None else None,
        'mono_retention_change':fold,
        'mono_retention_drop':-fold if fold is not None else None,
        'channel_imbalance_increase_db':delta('channel_imbalance_db'),
        'channel_dc_difference_increase':delta('channel_dc_difference'),
        'minimum_channel_rms_drop_db':-minlevel if minlevel is not None else None,
        'lr_balance_shift_db':b1-b0 if b1 is not None and b0 is not None else None,
    }


def synthetic_scenarios(seed: int = SEED):
    if type(seed) is not int:
        raise ValueError('Expected integer seed')
    rng=np.random.default_rng(seed)
    n=np.arange(FRAMES,dtype=np.float64)
    tone=np.sin(2*np.pi*1379*n/RATE)+.41*np.sin(2*np.pi*2801*n/RATE)
    independent=rng.normal(0,1,FRAMES)
    x=.4*tone+.02*independent
    y=.35*tone+.02*rng.normal(0,1,FRAMES)
    before=np.vstack((x,y)).astype(np.float32)
    # Each transformation targets a distinct, inspectable release-regression axis.
    return before, {
        'identity':before.copy(),
        'polarity_inverse':np.vstack((x,-y)).astype(np.float32),
        'right_gain_half':np.vstack((x,.5*y)).astype(np.float32),
        'right_gain_double':np.vstack((x,1.5*y)).astype(np.float32),
        'left_gain_half':np.vstack((.5*x,y)).astype(np.float32),
        'stereo_swap':np.vstack((y,x)).astype(np.float32),
        'right_mute':np.vstack((x,np.zeros_like(x))).astype(np.float32),
        'both_mute':np.zeros_like(before),
        'added_dc':np.vstack((x,y+.08)).astype(np.float32),
        'right_decorr':np.vstack((x,.2*rng.normal(0,1,FRAMES))).astype(np.float32),
        'uniform_gain_half':(.5*before).astype(np.float32),
    }


def measurements(seed=SEED):
    before,scenarios=synthetic_scenarios(seed)
    initial=reference_stereo_metrics(before)
    cases=[]
    for name,pcm in sorted(scenarios.items()):
        newer=reference_stereo_metrics(pcm)
        record={
            'name':name,
            'after':asdict(newer),
            'signed_change':reference_comparison(initial,newer),
            'frames':int(pcm.shape[1]),
            'channels':int(pcm.shape[0]),
        }
        cases.append(record)
    return {'protocol':'sonumio-stereo-release-numeric-study-v1',
            'source_kind':'synthetic-seeded-numpy', 'seed':seed,
            'sample_rate':RATE,'frames':FRAMES,
            'before':asdict(initial),'cases':cases,
            'physical_phase_measured':False,'perceptual_quality_assessed':False,
            'broadcast_compliance_verified':False}


def canonical_json_bytes(document):
    return (json.dumps(document,sort_keys=True,ensure_ascii=True,
            allow_nan=False,separators=(',',':'))+'\n').encode('ascii')


def main():
    result=measurements()
    payload=canonical_json_bytes(result)
    print(payload.decode('ascii'),end='')
    return sha256(payload).hexdigest()


if __name__=='__main__':
    main()
