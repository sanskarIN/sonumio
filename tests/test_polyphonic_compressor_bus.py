"""Opt-in normalized score compression and post-effect ownership."""
import json
from pathlib import Path

import numpy as np
import pytest

import sonumio.audio_core.polyphonic_compressor as bus
from sonumio.audio_core.linked_rms_compressor import LinkedRmsCompressor, LinkedRmsSettings
from sonumio.audio_core.polyphonic_synthesis import Note, PolyphonicRenderer, Settings, SynthesisError
from sonumio.audio_core.polyphonic_synthesis_io import parse_plan, render_wav


def make_score():
    return {
        "format": "sonumio-polyphonic-score-v1",
        "settings": {"sample_rate":24000, "polyphony":2, "gain_mode":"score"},
        "notes": [
            {"identity":"a", "key":62, "start":0, "stop":1000,
             "instrument":"sine", "velocity":127, "pan":-.2},
            {"identity":"b", "key":57, "start":224, "stop":1400,
             "instrument":"fm_keys", "velocity":120, "pan":.4},
        ],
    }


def parse(row):
    return parse_plan(json.dumps(row).encode())


def test_omitted_and_zero_state_bypass_match_canonical_wav():
    plain=make_score()
    bypass={**plain,"compressor_bus":{"threshold_dbfs":-38.,"bypass":True}}
    a,b=parse(plain),parse(bypass)
    assert type(a) is type(b) is PolyphonicRenderer
    assert render_wav(a,113)[0] == render_wav(b,347)[0]


@pytest.mark.parametrize("effect", ["delay","reverb"])
def test_effects_feed_compressor_after_their_tails_and_keep_geometry(effect):
    if effect=="delay":
        score=make_score()
        score["delay_bus"]={"frames":173,"wet":.4,"feedback":.4}
    else:
        path=Path(__file__).resolve().parents[1]/"examples/polyphonic_reverb_bus.json"
        score=json.loads(path.read_text(encoding="utf-8"))
    options={"threshold_dbfs":-35., "ratio":4.5, "attack_seconds":.001,
             "release_seconds":.02, "knee_db":5.}
    active={**score,"compressor_bus":options}
    dry=parse(score)
    zipped=parse(active)
    assert zipped.frames==dry.frames
    core=LinkedRmsCompressor(dry.settings.sample_rate,dry.settings.channels,
                             LinkedRmsSettings(**options))
    reference=[]
    for source in dry.blocks(503):
        packet=tuple(tuple(frame) for frame in source.tolist())
        reference.extend(core.process(packet).samples)
    got=np.concatenate(tuple(zipped.blocks(293)))
    np.testing.assert_array_equal(got.view(np.uint64),
                                  np.asarray(reference,dtype=np.float64).view(np.uint64))
    assert zipped.stats.clipping==0 and zipped.stats.peak<=1.
    assert zipped.post_mix_compressor_receipt()["peak_gain_reduction_db"]>0.
    rendered,report=render_wav(parse(active),191)
    replay,_=render_wav(parse(active),1001)
    assert rendered==replay and report["frames"]==dry.frames
    assert ("post_mix_reverb" in report)==(effect=="reverb")


@pytest.mark.parametrize("bad",[None,[],{"bypass":1},{"ratio":.8},
                                {"attack_seconds":-1.},{"tail_frames":100}])
def test_bad_controls_never_create_a_score(bad):
    with pytest.raises(SynthesisError,match="compressor_bus"):
        parse({**make_score(),"compressor_bus":bad})


def test_budget_and_effect_exclusivity_are_not_relaxed(monkeypatch):
    monkeypatch.setattr(bus,"MAX_COMPRESSOR_BUS_SAMPLES",100)
    score=make_score()
    with pytest.raises(SynthesisError,match="sample work"):
        parse({**score,"compressor_bus":{}})
    assert type(parse({**score,"compressor_bus":{"bypass":True}})) is PolyphonicRenderer
    score.update(delay_bus={"frames":95,"wet":.3},
                 reverb_bus={"wet":.3,"tail_frames":24000},compressor_bus={})
    with pytest.raises(SynthesisError,match="cannot both be active"):
        parse(score)


def test_out_of_range_upstream_fails_closed_without_reusing_cursor():
    class BrokenRenderer(PolyphonicRenderer):
        def render_block(self, frames):
            self.position += frames
            return np.full((frames, self.settings.channels),1.005,dtype=np.float64)
    base=BrokenRenderer([Note("intentional bad source",0,100,60)],Settings())
    renderer=bus.CompressorScoreRenderer(base,LinkedRmsSettings())
    with pytest.raises(SynthesisError,match="normalized sample"):
        renderer.render_block(2)
    assert base.position==2 and renderer.position==0
    with pytest.raises(SynthesisError,match="cannot continue"):
        renderer.render_block(2)
    with pytest.raises(SynthesisError,match="completed render"):
        renderer.post_mix_compressor_receipt()
