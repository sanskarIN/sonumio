import test from 'node:test';
import assert from 'node:assert/strict';
import {webcrypto} from 'node:crypto';
import {session, snapshot, region, clipStop, editPlan, previewSpec, waveform, sha256,
    inspectPreviewWav} from '../contract.mjs';
import {makeSession, responseSession, envelope, pcmWav} from './fixtures.mjs';

test('session snapshot preserves exact frame geometry and is immutable', () => {
    const raw = responseSession();
    const value = snapshot(raw);
    assert.equal(clipStop(value.session.clips[0]), 130);
    assert.equal(value.session.clips[1].reverse, true);
    assert.equal(value.session.clips[1].curve.points[1].frame, 49);
    assert.ok(Object.isFrozen(value.session.clips[1].curve.points[0]));
    raw.session.clips[0].start = 700;
    assert.equal(value.session.clips[0].start, 30);
    assert.throws(() => { value.session.clips[0].start = 20; }, TypeError);
});

const invalidSessions = [
    ['duplicate asset', model => model.assets.push({...model.assets[0]})],
    ['duplicate track', model => model.tracks[1].name = 'first'],
    ['duplicate clip', model => model.clips[1].name = 'a'],
    ['missing source', model => model.clips[0].source = 'absent'],
    ['missing track', model => model.clips[0].track = 'absent'],
    ['source rate mismatch', model => model.assets[0].sample_rate = 44100],
    ['invalid source name', model => model.assets[0].name = '../tone'],
    ['unsafe rate', model => model.sample_rate = Infinity],
    ['fractional frame', model => model.clips[0].start = .25],
    ['timeline overflow', model => model.clips[0].start = 750],
    ['source overflow', model => model.clips[0].source_stop = 401],
    ['empty clip', model => model.clips[0].source_stop = 10],
    ['stereo clip pan', model => model.clips[2].pan = .25],
    ['overlapping fades', model => model.clips[0].fade_in = 99],
    ['unknown fade shape', model => model.clips[0].fade_shape = 'invalid'],
    ['implicit offset', model => model.clips[0].envelope_offset = 1],
    ['short envelope', model => model.clips[0].envelope_frames = 99],
    ['negative gain', model => model.master_gain = -.1],
    ['nonboolean mute', model => model.tracks[0].mute = 0],
    ['unordered automation', model => model.clips[1].curve.points.reverse()],
    ['outside automation', model => model.clips[1].curve.points[1].frame = 50],
    ['invalid digest', model => model.assets[0].sha256 = 'bad'],
    ['empty track list', model => model.tracks = []],
    ['unknown format', model => model.format = 'old'],
];
for (const [name, mutate] of invalidSessions) {
    test('rejects ' + name, () => {
        const model = makeSession();
        mutate(model);
        assert.throws(() => session(model));
    });
}

test('summary counts and revision are validated independently of model', () => {
    for (const patch of [{clips: 2}, {channels: 1}, {revision: -1}, {session_token: 'invalid'},
        {archive_bytes: 17 * 1024 * 1024}, {ephemeral: false}]) {
        assert.throws(() => snapshot(responseSession(makeSession(), patch)));
    }
});

test('half-open ranges reject empty and out-of-bounds values', () => {
    assert.deepEqual(region({start: 0, stop: 800}, 800), {start: 0, stop: 800});
    for (const value of [{start: -1, stop: 5}, {start: 4, stop: 4}, {start: 5, stop: 801}]) {
        assert.throws(() => region(value, 800));
    }
});

test('edit receipt uses manifest rather than archive digest', () => {
    const current = snapshot(responseSession());
    const operation = {op: 'master-gain', gain: .25};
    const value = JSON.parse(editPlan(current, [operation]));
    assert.equal(value.expected_session_sha256, current.session_sha256);
    assert.notEqual(value.expected_session_sha256, current.archive_sha256);
    assert.deepEqual(value.operations, [operation]);
    assert.throws(() => editPlan(current, []));
    assert.throws(() => editPlan(current, Array(129).fill(operation)));
});

test('preview limits and known tracks are enforced', () => {
    const model = makeSession();
    assert.deepEqual(previewSpec(model, {start: 5, stop: 25}), {
        start: 5, stop: 25, track: null, gain: 1, bins: 256,
    });
    assert.throws(() => previewSpec(model, {start: 0, stop: 50, track: 'missing'}));
    assert.throws(() => previewSpec(model, {start: 0, stop: 50, gain: 2}));
    assert.throws(() => previewSpec({...model, frames: 90000}, {start: 0, stop: 80001}));
});

test('waveform bin coverage and ordered extrema are checked', () => {
    const value = envelope(0, 20, 2);
    const report = waveform(value, {start: 0, stop: 20}, 8000, 2);
    assert.equal(report.bins.length, 2);
    assert.ok(Object.isFrozen(report.bins[0].channels));
    for (const change of [
        row => row.bins[1].start_frame = 11,
        row => row.bins[1].stop_frame = 19,
        row => row.bins[0].channels.pop(),
        row => row.bins[0].channels[0].minimum = 1,
        row => row.complete = false,
        row => row.sample_rate = 44100,
    ]) {
        const bad = envelope(0, 20, 2);
        change(bad);
        assert.throws(() => waveform(bad, {start: 0, stop: 20}, 8000, 2));
    }
});

test('browser SHA256 matches a known digest', async () => {
    assert.equal(await sha256(new TextEncoder().encode('abc'), webcrypto.subtle),
        'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
});

test('valid PCM geometry and invalid RIFF or sample counts', () => {
    const good = pcmWav(32, 2, 8000);
    assert.deepEqual(inspectPreviewWav(good, {frames: 32, rate: 8000, channels: 2}),
        {frames: 32, sample_rate: 8000, channels: 2});
    assert.throws(() => inspectPreviewWav(good, {frames: 31, rate: 8000, channels: 2}));
    assert.throws(() => inspectPreviewWav(good.slice(0, -1), {frames: 32, rate: 8000, channels: 2}));
    const bad = good.slice(0);
    new DataView(bad).setUint16(34, 32, true);
    assert.throws(() => inspectPreviewWav(bad, {frames: 32, rate: 8000, channels: 2}));
});
