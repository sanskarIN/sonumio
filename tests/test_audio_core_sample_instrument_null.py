"""Null test exports compare signed residuals to independent PCM references."""
from hashlib import sha256

import numpy as np
import pytest

from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_instrument_compare import PartPair
from sonumio.audio_core.sample_instrument_null import export_instrument_null
from sonumio.audio_core.sample_preview_export import ExportSettings
from sonumio.audio_core.sample_sequence import SequenceError
from sonumio.audio_core.waveio import decode_wav_bytes
from test_audio_core_sample_instrument_compare import plan
from test_audio_core_sample_instrument_merge import setup,change_note


@pytest.mark.parametrize('bits',[8,16,24,32])
def test_zero_null_has_exact_zero_pcm(bits,tmp_path):
    base=setup();out=tmp_path/'null.wav'
    result=export_instrument_null(out,base,base,plan(base,base),settings=ExportSettings(bits),block_frames=3)
    assert result.comparison['samples_equal'] and result.effective_peak==0.
    np.testing.assert_array_equal(decode_wav_bytes(out.read_bytes()).samples,np.zeros((1,24)))
    assert result.wav.wav_sha256==sha256(out.read_bytes()).hexdigest()


def test_signed_aligned_residual_and_part_selection(tmp_path):
    base=setup();after=change_note(base,key=72)
    p=plan(base,after,a=(2,20),b=(4,22),pairs=(PartPair('only','main','main'),))
    result=export_instrument_null(tmp_path/'null.wav',base,after,p,stream='only',gain_db=-6.,block_frames=3,
        settings=ExportSettings(24))
    a=base.prepare().render(p.before_region,retain_parts=('main',)).parts['main'].samples.astype(np.float64)
    b=after.prepare().render(p.after_region,retain_parts=('main',)).parts['main'].samples.astype(np.float64)
    expected=(b-a)*10**(-.3)
    actual=decode_wav_bytes(result.wav.path.read_bytes()).samples
    np.testing.assert_allclose(actual,expected,atol=2**-23,rtol=0)
    assert result.effective_peak==pytest.approx(np.max(np.abs(expected)))
    assert result.summary()['difference_direction']=='after-minus-before'


def test_dither_and_block_partition_invariance(tmp_path):
    a=setup();b=change_note(a,key=62);p=plan(a,b);settings=ExportSettings(16,dither_seed=44)
    x=export_instrument_null(tmp_path/'a.wav',a,b,p,settings=settings,block_frames=3)
    y=export_instrument_null(tmp_path/'b.wav',a,b,p,settings=settings,block_frames=11)
    assert x.wav.wav_sha256==y.wav.wav_sha256 and x.comparison==y.comparison


def test_overrange_and_checksum_failure_preserve_destination(tmp_path):
    a=setup(values=np.full(16,-.9));b=setup(values=np.full(16,.9));p=plan(a,b)
    out=tmp_path/'out.wav';out.write_bytes(b'keep')
    with pytest.raises(SequenceError,match='normalized range'):
        export_instrument_null(out,a,b,p,overwrite=True)
    assert out.read_bytes()==b'keep'
    with pytest.raises(AudioIntegrityError):export_instrument_null(out,a,b,p,overwrite=True,
        settings=ExportSettings(24,allow_clipping=True),expected_sha256='0'*64)
    assert out.read_bytes()==b'keep'
    result=export_instrument_null(out,a,b,p,overwrite=True,settings=ExportSettings(24,headroom_db=-6))
    assert result.effective_peak<1. and result.overrange_samples==0


def test_unknown_stream_fails_before_write(tmp_path):
    a=setup();out=tmp_path/'bad.wav'
    with pytest.raises(SequenceError,match='unknown comparison stream'):
        export_instrument_null(out,a,a,plan(a,a),stream='missing')
    assert not out.exists()
