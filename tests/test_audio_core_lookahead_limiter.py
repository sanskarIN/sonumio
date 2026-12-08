"""Sample-peak safety, finite lookahead and linked gain invariants."""
import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer, AudioLayout
from sonumio.audio_core.errors import AudioContractError, AudioLimitError
from sonumio.audio_core.lookahead_limiter import (
    LookaheadSettings, limiter_envelope, limit_audio,
)


@pytest.mark.parametrize("lookahead", [0,1,5,10])
@pytest.mark.parametrize("release", [0,1,50])
def test_envelope_never_exceeds_required_gain(lookahead,release):
    rng=np.random.default_rng(4)
    peaks=rng.uniform(0,3,3001)
    settings=LookaheadSettings(-3,lookahead,release)
    gain=limiter_envelope(peaks,8000,settings)
    assert np.all(gain<=1) and np.all(gain>0)
    assert np.all(gain*peaks<=settings.ceiling+1e-14)


def test_single_peak_anticipation_bounded_by_declared_lookahead():
    peaks=np.full(300,.1)
    peaks[150]=2
    cfg=LookaheadSettings(0,5,0)
    gain=limiter_envelope(peaks,8000,cfg)
    n=cfg.lookahead_frames(8000)
    np.testing.assert_allclose(gain[:151-n],np.ones(151-n),atol=1e-14,rtol=0)
    assert np.all(np.diff(gain[150-n:151])<=0)
    assert gain[150]==.5
    np.testing.assert_array_equal(gain[151:],np.ones(149))


def test_release_extends_attenuation_without_violating_sample_cap():
    peaks=np.full(1000,.1)
    peaks[400]=2
    cfg=LookaheadSettings(0,0,10)
    gain=limiter_envelope(peaks,8000,cfg)
    assert gain[400]==.5
    assert .5<gain[401]<1.
    assert np.all(np.diff(gain[400:])>=0)
    assert gain[-1]>.99


def test_channel_linked_no_clipping_and_geometry():
    source=np.vstack((np.linspace(-2,2,2000),np.linspace(-1,1,2000))).astype(np.float32)
    layout=AudioLayout(2,"stereo",("A","B"))
    audio=make_buffer(source,24000,layout=layout)
    cfg=LookaheadSettings(-1,5,50)
    out=limit_audio(audio,cfg)
    assert out.audio.spec==audio.spec
    np.testing.assert_array_equal(out.audio.samples[0],out.audio.samples[1]*2)
    assert out.report.output_peak<=cfg.ceiling
    assert out.report.maximum_reduction_db>0
    assert out.report.attenuated_frames>0
    assert not out.report.as_dict()["hard_clipping_applied"]
    np.testing.assert_array_equal(audio.samples,source)


@pytest.mark.parametrize("level",[0.,.1,.5])
def test_unlimited_input_is_exact_identity(level):
    audio=make_buffer(np.full(201,level,dtype=np.float32),8000)
    out=limit_audio(audio)
    np.testing.assert_array_equal(out.audio.samples,audio.samples)
    assert out.report.minimum_gain==1.
    assert out.report.attenuated_frames==0


@pytest.mark.parametrize("kwargs",[
    {"ceiling_dbfs":True},{"ceiling_dbfs":1},{"ceiling_dbfs":float("nan")},
    {"lookahead_ms":-1},{"lookahead_ms":101},{"release_ms":True},{"release_ms":2001},
])
def test_invalid_settings(kwargs):
    with pytest.raises(AudioContractError):
        LookaheadSettings(**kwargs)


@pytest.mark.parametrize("peaks",[
    np.array([],dtype=np.float64),np.array([-1.]),np.array([np.nan]),
    np.ones((2,3)),np.array([1],dtype=np.int64),
])
def test_invalid_peak_vectors(peaks):
    with pytest.raises(AudioContractError):
        limiter_envelope(peaks,8000)


def test_limiter_preflight(monkeypatch):
    import sonumio.audio_core.lookahead_limiter as module
    monkeypatch.setattr(module,"MAX_LIMITER_BYTES",100)
    audio=make_buffer(np.ones(100,dtype=np.float32),8000)
    with pytest.raises(AudioLimitError,match="working-memory"):
        limit_audio(audio)


def _whole_array_reference(source, sample_rate, settings):
    """Pre-tiling float64 signal path and smoothing recurrence."""
    source = source.astype(np.float64)
    peaks = np.max(np.abs(source), axis=0)
    gain = np.ones(len(peaks), dtype=np.float64)
    over = peaks > settings.ceiling
    gain[over] = settings.ceiling / peaks[over]
    lookahead = settings.lookahead_frames(sample_rate)
    if lookahead:
        slope = (1. - float(gain.min())) / lookahead
        previous = 1.
        for index in range(len(gain) - 1, -1, -1):
            previous = min(gain[index], previous + slope)
            gain[index] = previous
    if settings.release_ms:
        import math

        coefficient = math.exp(-1 / (sample_rate * settings.release_ms / 1000))
        previous = 1.
        for index in range(len(gain)):
            previous = min(gain[index], 1 - (1 - previous) * coefficient)
            gain[index] = previous
    return (source * gain).astype(np.float32), gain


@pytest.mark.parametrize("channels", [1, 2, 8])
@pytest.mark.parametrize("frames", [12, 13, 14, 37])
@pytest.mark.parametrize("lookahead,release", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_tiled_limiter_matches_whole_array_reference(monkeypatch, channels, frames,
                                                    lookahead, release):
    from sonumio.audio_core import lookahead_limiter as module

    monkeypatch.setattr(module, "_LIMITER_TILE_FRAMES", 13)
    rng = np.random.default_rng(98)
    source = rng.uniform(-0.23, 0.23, (channels, frames)).astype(np.float32)
    source[:, 0] = -0.
    # Put events immediately before and after a tile boundary if available,
    # and on the last frame even when the final tile is only one frame.
    source[-1, 12::13] = 3.125
    source[0, 13::13] = -4.25
    source[-1, -1] = np.finfo(np.float32).max
    settings = LookaheadSettings(-2.75, lookahead, release)
    audio = make_buffer(source, 8000)
    expected, gain = _whole_array_reference(source, audio.sample_rate, settings)
    result = limit_audio(audio, settings)
    np.testing.assert_array_equal(result.audio.samples.view(np.uint32), expected.view(np.uint32))
    assert result.audio.spec == audio.spec
    assert result.report.minimum_gain == float(gain.min())
    assert result.report.mean_reduction_db == float(np.mean(-20 * np.log10(gain)))
    assert result.report.attenuated_frames == int(np.count_nonzero(gain < 1))
    assert result.report.output_peak == float(np.max(np.abs(expected)))
    assert result.report.output_peak <= settings.ceiling
    np.testing.assert_array_equal(
        audio.samples.view(np.uint32), source.view(np.uint32)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tiled_envelope_preserves_strided_input_precision(monkeypatch, dtype):
    from sonumio.audio_core import lookahead_limiter as module

    monkeypatch.setattr(module, "_LIMITER_TILE_FRAMES", 3)
    backing = np.linspace(0., 5., 43).astype(dtype)
    peaks = backing[::-2]
    before = peaks.copy()
    cfg = LookaheadSettings(-7.12, 0, 0)
    explicit = np.ones(len(peaks), dtype=np.float64)
    for index, peak in enumerate(peaks):
        if float(peak) > cfg.ceiling:
            explicit[index] = cfg.ceiling / float(peak)
    np.testing.assert_array_equal(limiter_envelope(peaks, 8000, cfg), explicit)
    np.testing.assert_array_equal(peaks, before)


def test_envelope_rejects_overbudget_metadata_before_reading_samples(monkeypatch):
    from sonumio.audio_core import lookahead_limiter as module

    class UnreadablePeaks(np.ndarray):
        def min(self):
            pytest.fail("oversize input must not be scanned")

        def max(self):
            pytest.fail("oversize input must not be scanned")

        def __array_ufunc__(self, *args, **kwargs):
            pytest.fail("oversize input must not be scanned")

    monkeypatch.setattr(module, "MAX_LIMITER_FRAMES", 2)
    peaks = np.ones(3, dtype=np.float64).view(UnreadablePeaks)
    with pytest.raises(AudioLimitError, match="working budget"):
        limiter_envelope(peaks, 8000)
