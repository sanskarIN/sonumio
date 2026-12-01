import test from 'node:test';
import assert from 'node:assert/strict';
import {makeSession} from './fixtures.mjs';
import {intersect, visibleClips, frameAt, xAt, zoomRegion, panRegion, laneLayout, uniqueName,
    addClip, moveClip, splitClip, trimClip, patchClip, patchTrack, previewRegion, ArchiveHistory} from '../editor.mjs';
import {gridStep, hitClip, timelineHeight} from '../plots.mjs';

test('frame mapping has explicit clamped endpoints', () => {
    const span = {start: 100, stop: 300};
    assert.equal(frameAt(-1, 200, span), 100);
    assert.equal(frameAt(200, 200, span), 300);
    assert.equal(frameAt(90, 200, span), 190);
    assert.equal(xAt(190, 200, span), 90);
    assert.equal(intersect({start: 1, stop: 2}, {start: 2, stop: 3}), null);
    assert.deepEqual(intersect({start: 1, stop: 5}, {start: 2, stop: 3}), {start: 2, stop: 3});
});

test('zoom preserves anchor and panning clamps both boundaries', () => {
    const model = makeSession();
    const span = {start: 100, stop: 500};
    assert.deepEqual(zoomRegion(model, span, .5, 300), {start: 200, stop: 400});
    assert.deepEqual(zoomRegion(model, span, 10, 300), {start: 0, stop: 800});
    assert.deepEqual(panRegion(model, span, -1000), {start: 0, stop: 400});
    assert.deepEqual(panRegion(model, span, 1000), {start: 400, stop: 800});
});

test('overlap lanes never intersect in the same lane', () => {
    const model = makeSession();
    const rows = visibleClips(model, {start: 0, stop: 800}, 'first');
    const layout = laneLayout(rows);
    assert.equal(layout.lanes, 2);
    assert.deepEqual(layout.rows.map(row => [row.clip.name, row.lane]), [['a', 0], ['b', 1]]);
    assert.deepEqual(visibleClips(model, {start: 130, stop: 200}, 'first'), []);
    assert.ok(timelineHeight(model, {start: 0, stop: 800}) > 100);
});

test('unique identity suffix never exceeds protocol bounds', () => {
    const prefix = 'x'.repeat(64);
    const names = [{name: prefix}, {name: prefix.slice(0, 62) + '-2'}];
    const result = uniqueName(names, prefix);
    assert.equal(result.length, 64);
    assert.equal(result, prefix.slice(0, 62) + '-3');
});

test('place operation preserves exact source subinterval', () => {
    const model = makeSession();
    const spec = {name: 'd', track: 'first', source: 'tone', start: 300, source_start: 17, source_stop: 37};
    assert.deepEqual(addClip(model, spec), {op: 'add-clip', clip: spec});
    for (const patch of [{name: 'a'}, {track: 'missing'}, {source_stop: 401}, {start: 799}]) {
        assert.throws(() => addClip(model, {...spec, ...patch}));
    }
});

test('move split and trim keep integer frame boundaries', () => {
    const model = makeSession();
    assert.deepEqual(moveClip(model, 'a', 700, 'second'), {op: 'move-clip', name: 'a', start: 700, track: 'second'});
    assert.throws(() => moveClip(model, 'a', 701, 'second'));
    assert.deepEqual(splitClip(model, 'a', 31, 'a-right'), {op: 'split-clip', name: 'a', frame: 31, right_name: 'a-right'});
    assert.throws(() => splitClip(model, 'a', 130, 'a-right'));
    assert.throws(() => splitClip(model, 'a', 31, 'b'));
    assert.deepEqual(trimClip(model, 'a', 35, 120), {op: 'trim-clip', name: 'a', start: 35, stop: 120});
    assert.throws(() => trimClip(model, 'a', 29, 120));
});

test('property edits preserve hidden automation and source identities', () => {
    const model = makeSession();
    const operation = patchClip(model, 'b', {gain: .2, pan: 0, reverse: false});
    assert.deepEqual(operation.clip.curve, model.clips[1].curve);
    assert.equal(operation.clip.source, 'tone');
    assert.throws(() => patchClip(model, 'c', {gain: 1, pan: .1, reverse: false}));
    const track = patchTrack(model, 'second', {gain: 0, pan: 1, mute: true});
    assert.equal(track.track.name, 'second');
    assert.equal(track.track.mute, true);
    assert.equal(model.tracks[1].mute, false);
});

test('preview from end playhead remains nonempty', () => {
    assert.deepEqual(previewRegion(makeSession(), 800), {start: 799, stop: 800});
});

test('ruler steps and layered hit testing are deterministic', () => {
    assert.equal(gridStep({start: 0, stop: 1000}, 900), 100);
    const rows = [{name: 'bottom', x: 0, y: 0, width: 20, height: 20},
        {name: 'top', x: 10, y: 10, width: 20, height: 20}];
    assert.equal(hitClip(rows, 15, 15), 'top');
    assert.equal(hitClip(rows, 30, 30), null);
});

function row(value, length = 100) {
    return {bytes: new Uint8Array(length).fill(value).buffer, digest: String(value)};
}

test('history snapshots copy bytes and evict oldest entries', () => {
    const history = new ArchiveHistory(1024, 2);
    const first = row(1);
    history.record(first);
    new Uint8Array(first.bytes)[0] = 99;
    assert.equal(new Uint8Array(history.undo[0].bytes)[0], 1);
    history.record(row(2));
    history.record(row(3));
    assert.deepEqual(history.undo.map(item => item.digest), ['2', '3']);
    assert.equal(history.record(row(4, 1025)), false);
});

test('history restoration updates stacks only after confirmed server success', async () => {
    const history = new ArchiveHistory(1024, 3);
    history.record(row(1));
    const client = {
        current: {archive_sha256: '2'},
        async archive() { return row(2).bytes; },
        async restore() { throw new Error('stale'); },
    };
    await assert.rejects(history.travel('undo', client), /stale/);
    assert.equal(history.undo.length, 1);
    assert.equal(history.redo.length, 0);
    client.restore = async (_, digest) => { client.current = {archive_sha256: digest}; };
    await history.travel('undo', client);
    assert.equal(client.current.archive_sha256, '1');
    assert.equal(history.undo.length, 0);
    assert.equal(history.redo[0].digest, '2');
    history.record(row(3));
    assert.equal(history.redo.length, 0);
});
