"""Clip asset operations retain exact source frames and immutable sessions."""
from dataclasses import replace

import numpy as np
import pytest

from sonumio.audio_core.contracts import make_buffer
from sonumio.audio_core.errors import AudioIntegrityError
from sonumio.audio_core.sample_asset_identity import SourceIdentity
from sonumio.audio_core.sample_clip_assets import (
    add_asset, asset_usage, compact_assets, crop_asset, deduplicate_assets,
    prune_unused_assets, remove_asset, rename_asset, replace_asset,
)
from sonumio.audio_core.sample_clip_model import (
    AudioClip, ClipGainCurve, ClipGainPoint, ClipSession, ClipTrack,
)
from sonumio.audio_core.sample_clip_render import ClipRenderOptions, render_clips
from sonumio.audio_core.sample_sequence import SequenceError


def fixture():
    audio = make_buffer(np.linspace(-0.3, 0.4, 100, dtype=np.float32)[None, :], 8000)
    unused = make_buffer(np.zeros((1, 10), dtype=np.float32), 8000)
    sources = {"a": audio, "duplicate": audio, "unused": unused}
    assets = tuple(SourceIdentity.from_audio(k, v) for k, v in sources.items())
    clips = (
        AudioClip("first", "track", "a", 5, 10, 30, fade_in=4, fade_out=3),
        AudioClip("reverse", "track", "a", 40, 20, 45, reverse=True,
                  curve=ClipGainCurve((ClipGainPoint(0, 0.2), ClipGainPoint(19, 0.9)))),
        AudioClip("third", "track", "duplicate", 70, 80, 95),
    )
    return ClipSession(8000, 100, 1, assets, (ClipTrack("track"),), clips), sources


def rendered(session, sources):
    return render_clips(session, sources, ClipRenderOptions(session.region, block_frames=7)).audio.samples


def unchanged_pcm(before, sources, result):
    np.testing.assert_array_equal(rendered(before, sources),
                                  rendered(result.session, result.sources))


def test_add_and_rename():
    session, sources = fixture()
    result = add_asset(session, sources, "extra", sources["a"])
    assert len(result.session.assets) == 4
    assert "extra" not in sources
    renamed = rename_asset(result.session, result.sources, "a", "renamed",
                           expected_sha256=session.assets[0].sha256)
    assert "a" not in renamed.sources
    assert {c.source for c in renamed.session.clips} == {"renamed", "duplicate"}
    unchanged_pcm(session, sources, renamed)


def test_rename_collision_and_stale():
    session, sources = fixture()
    with pytest.raises(SequenceError, match="already exists"):
        rename_asset(session, sources, "a", "duplicate",
                     expected_sha256=session.assets[0].sha256)
    with pytest.raises(AudioIntegrityError, match="revision"):
        rename_asset(session, sources, "a", "other", expected_sha256="0"*64)


def test_remove_requires_permission():
    session, sources = fixture()
    with pytest.raises(SequenceError, match="in use"):
        remove_asset(session, sources, "a", expected_sha256=session.assets[0].sha256)
    result = remove_asset(session, sources, "a", expected_sha256=session.assets[0].sha256,
                          remove_clips=True)
    assert [c.name for c in result.session.clips] == ["third"]
    assert "a" not in result.sources
    assert len(session.clips) == 3


def test_prune_unused():
    session, sources = fixture()
    result = prune_unused_assets(session, sources)
    assert set(result.sources) == {"a", "duplicate"}
    unchanged_pcm(session, sources, result)


def test_crop_preserves_reverse_and_envelope():
    session, sources = fixture()
    result = crop_asset(session, sources, "a", 10, 45,
                        expected_sha256=session.assets[0].sha256)
    assert result.sources["a"].frames == 35
    assert result.session.clips[0].source_start == 0
    assert result.session.clips[1].source_stop == 35
    assert result.session.clips[1].curve == session.clips[1].curve
    unchanged_pcm(session, sources, result)


@pytest.mark.parametrize("start,stop", [(11, 45), (10, 44), (0, 20)])
def test_crop_rejects_reference_loss(start, stop):
    session, sources = fixture()
    with pytest.raises(SequenceError, match="intersects"):
        crop_asset(session, sources, "a", start, stop,
                   expected_sha256=session.assets[0].sha256)


def test_compact_and_padding():
    session, sources = fixture()
    result = compact_assets(session, sources, padding_frames=3, remove_unused=True)
    assert result.sources["a"].frames == 41
    assert result.sources["duplicate"].frames == 21
    assert "unused" not in result.sources
    unchanged_pcm(session, sources, result)


def test_deduplicate_exact_identity_only():
    session, sources = fixture()
    result = deduplicate_assets(session, sources)
    assert dict(result.aliases) == {"duplicate": "a"}
    assert set(result.edit.sources) == {"a", "unused"}
    unchanged_pcm(session, sources, result.edit)


def test_asset_usage_uses_union_not_sum():
    session, sources = fixture()
    report = asset_usage(session, sources)
    row = report["assets"][0]
    assert row["references"] == 2
    assert row["used_frames"] == 35
    assert row["unused_frames"] == 65
    assert row["referenced_intervals"] == [[10, 45]]
    assert report["assets"][2]["used_frames"] == 0


def test_replacement_requires_explicit_acceptance():
    session, sources = fixture()
    new = make_buffer(np.zeros((1, 100), dtype=np.float32), 8000)
    expected = session.assets[0].sha256
    with pytest.raises(AudioIntegrityError, match="explicit"):
        replace_asset(session, sources, "a", new, expected_sha256=expected)
    result = replace_asset(session, sources, "a", new, expected_sha256=expected,
                           accept_changed_pcm=True)
    assert result.session.clips == session.clips
    assert result.session.assets[0].sha256 != expected
    assert result.sources["a"] is new


def test_replacement_rejects_short_or_wrong_clock():
    session, sources = fixture()
    for audio in (make_buffer(np.zeros((1, 44), dtype=np.float32), 8000),
                  make_buffer(np.zeros((1, 100), dtype=np.float32), 16000)):
        with pytest.raises(SequenceError):
            replace_asset(session, sources, "a", audio,
                          expected_sha256=session.assets[0].sha256,
                          accept_changed_pcm=True)


def test_verify_binding_before_edits():
    session, sources = fixture()
    broken = dict(sources, a=sources["unused"])
    with pytest.raises(AudioIntegrityError):
        prune_unused_assets(session, broken)


def test_deduplication_retains_geometry():
    session, sources = fixture()
    changed = make_buffer(sources["a"].samples[:, :90], 8000)
    assets = tuple(SourceIdentity.from_audio("duplicate", changed)
                   if a.name == "duplicate" else a for a in session.assets)
    clips = tuple(replace(c, source_stop=90) if c.source == "duplicate" else c
                  for c in session.clips)
    session = replace(session, assets=assets, clips=clips)
    result = deduplicate_assets(session, dict(sources, duplicate=changed))
    assert not result.aliases
