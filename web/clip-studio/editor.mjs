// Pure geometry and edit builders; no DOM or network dependencies.
import {assert, integer, finite, label, clipStop, region, MAX_FRAMES} from './contract.mjs';

export function intersect(a, b) {
    const start = Math.max(a.start, b.start);
    const stop = Math.min(a.stop, b.stop);
    return start < stop ? {start, stop} : null;
}
export function visibleClips(model, span, track) {
    region(span, model.frames);
    return model.clips.filter(clip => clip.track === track &&
        intersect({start: clip.start, stop: clipStop(clip)}, span));
}
export function frameAt(x, width, span) {
    finite(width, 1, 100000, 'timeline width');
    assert(Number.isFinite(x), 'Invalid timeline position');
    return Math.max(span.start, Math.min(span.stop,
        span.start + Math.round(x / width * (span.stop - span.start))));
}
export function xAt(frame, width, span) {
    return (frame - span.start) / (span.stop - span.start) * width;
}
export function zoomRegion(model, span, factor, anchor) {
    region(span, model.frames);
    finite(factor, .01, 100, 'zoom factor');
    integer(anchor, span.start, span.stop, 'zoom anchor');
    const oldLength = span.stop - span.start;
    const length = Math.max(1, Math.min(model.frames, Math.round(oldLength * factor)));
    const fraction = (anchor - span.start) / oldLength;
    const start = Math.max(0, Math.min(model.frames - length, Math.round(anchor - fraction * length)));
    return {start, stop: start + length};
}
export function panRegion(model, span, delta) {
    region(span, model.frames);
    integer(delta, -MAX_FRAMES, MAX_FRAMES, 'pan delta');
    const length = span.stop - span.start;
    const start = Math.max(0, Math.min(model.frames - length, span.start + delta));
    return {start, stop: start + length};
}
export function laneLayout(clips) {
    const ordered = [...clips].sort((a, b) => a.start - b.start || clipStop(a) - clipStop(b) || a.name.localeCompare(b.name));
    const stops = [];
    const rows = [];
    for (const clip of ordered) {
        let lane = stops.findIndex(stop => stop <= clip.start);
        if (lane < 0) lane = stops.length;
        stops[lane] = clipStop(clip);
        rows.push({clip, lane});
    }
    return {lanes: Math.max(1, stops.length), rows};
}
export function uniqueName(rows, prefix) {
    label(prefix, 'identity prefix');
    const names = new Set(rows.map(row => row.name));
    if (!names.has(prefix)) return prefix;
    for (let index = 2; index <= 100000; index++) {
        const suffix = '-' + index;
        const candidate = prefix.slice(0, 64 - suffix.length) + suffix;
        if (!names.has(candidate)) return candidate;
    }
    throw new Error('No unused identity');
}
function findClip(model, name) {
    const clip = model.clips.find(row => row.name === name);
    assert(clip, 'Select a clip first');
    return clip;
}
export function addClip(model, {name, track, source, start, source_start, source_stop}) {
    label(name, 'clip name');
    assert(!model.clips.some(row => row.name === name), 'Clip name already exists');
    assert(model.tracks.some(row => row.name === track), 'Unknown track');
    const asset = model.assets.find(row => row.name === source);
    assert(asset, 'Select an imported source');
    integer(source_start, 0, asset.frames - 1, 'source start');
    integer(source_stop, source_start + 1, asset.frames, 'source stop');
    integer(start, 0, model.frames - (source_stop - source_start), 'clip start');
    return {op: 'add-clip', clip: {name, track, source, start, source_start, source_stop}};
}
export function moveClip(model, name, start, track) {
    const clip = findClip(model, name);
    integer(start, 0, model.frames - (clip.source_stop - clip.source_start), 'clip start');
    assert(model.tracks.some(row => row.name === track), 'Unknown track');
    return {op: 'move-clip', name, start, track};
}
export function splitClip(model, name, frame, rightName) {
    const clip = findClip(model, name);
    integer(frame, clip.start + 1, clipStop(clip) - 1, 'split frame');
    label(rightName, 'right clip name');
    assert(!model.clips.some(row => row.name === rightName), 'Right clip name already exists');
    return {op: 'split-clip', name, frame, right_name: rightName};
}
export function trimClip(model, name, start, stop) {
    const clip = findClip(model, name);
    integer(start, clip.start, clipStop(clip) - 1, 'trim start');
    integer(stop, start + 1, clipStop(clip), 'trim stop');
    return {op: 'trim-clip', name, start, stop};
}
export function patchClip(model, name, {gain, pan, reverse}) {
    const clip = findClip(model, name);
    const source = model.assets.find(row => row.name === clip.source);
    const canPan = model.channels === 2 && source.channels === 1;
    assert(typeof reverse === 'boolean', 'Invalid reverse flag');
    return {op: 'replace-clip', clip: {...clip,
        gain: finite(gain, 0, 4, 'clip gain'),
        pan: finite(pan, canPan ? -1 : 0, canPan ? 1 : 0, 'clip pan'), reverse}};
}
export function patchTrack(model, name, {gain, pan, mute}) {
    const track = model.tracks.find(row => row.name === name);
    assert(track, 'Unknown track');
    assert(typeof mute === 'boolean', 'Invalid mute flag');
    return {op: 'replace-track', track: {...track, gain: finite(gain, 0, 4, 'track gain'),
        pan: finite(pan, model.channels === 2 ? -1 : 0, model.channels === 2 ? 1 : 0, 'track pan'), mute}};
}
export function previewRegion(model, playhead, preferredSeconds = 5) {
    integer(playhead, 0, model.frames, 'playhead');
    finite(preferredSeconds, .001, 10, 'preview duration');
    const start = Math.min(playhead, model.frames - 1);
    return {start, stop: Math.min(model.frames, start + Math.max(1, Math.round(preferredSeconds * model.sample_rate)))};
}
export class ArchiveHistory {
    constructor(maxBytes = 24 * 1024 * 1024, maxEntries = 12) {
        this.maxBytes = integer(maxBytes, 1024, 64 * 1024 * 1024, 'history byte cap');
        this.maxEntries = integer(maxEntries, 1, 64, 'history entry cap');
        this.undo = [];
        this.redo = [];
    }
    clear() {
        this.undo.length = 0;
        this.redo.length = 0;
    }
    get bytes() {
        return [...this.undo, ...this.redo].reduce((sum, row) => sum + row.bytes.byteLength, 0);
    }
    push(stack, row) {
        assert(row.bytes instanceof ArrayBuffer, 'Invalid history archive');
        if (row.bytes.byteLength > this.maxBytes) return false;
        stack.push({bytes: row.bytes.slice(0), digest: row.digest});
        while (this.bytes > this.maxBytes || this.undo.length + this.redo.length > this.maxEntries) {
            const other = stack === this.undo ? this.redo : this.undo;
            if (other.length) other.shift();
            else stack.shift();
        }
        return stack.length > 0;
    }
    record(row) {
        this.redo.length = 0;
        return this.push(this.undo, row);
    }
    async travel(direction, client) {
        assert(direction === 'undo' || direction === 'redo', 'Invalid history direction');
        const source = direction === 'undo' ? this.undo : this.redo;
        const target = direction === 'undo' ? this.redo : this.undo;
        assert(source.length, 'No ' + direction + ' revision');
        const next = source[source.length - 1];
        const before = {bytes: await client.archive(), digest: client.current.archive_sha256};
        await client.restore(next.bytes, next.digest);
        source.pop();
        this.push(target, before);
        return client.current;
    }
}
