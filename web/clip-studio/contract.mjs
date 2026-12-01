// Strict browser display contracts; Python remains the authoritative validator.
export const MAX_FRAMES = 23040000;
export const MAX_ARCHIVE = 16 * 1024 * 1024;
export const LABEL = /^[A-Za-z0-9_.-]{1,64}$/;
export const HEX = /^[a-f0-9]{64}$/;
export function assert(condition, message) {
    if (!condition) throw new Error(message);
}
export function object(value, name) {
    assert(value !== null && typeof value === 'object' && !Array.isArray(value), 'Invalid ' + name);
    return value;
}
export function array(value, min, max, name) {
    assert(Array.isArray(value) && value.length >= min && value.length <= max, 'Invalid ' + name);
    return value;
}
export function integer(value, low, high, name) {
    assert(Number.isSafeInteger(value) && value >= low && value <= high, 'Invalid ' + name);
    return value;
}
export function finite(value, low, high, name) {
    assert(typeof value === 'number' && Number.isFinite(value) && value >= low && value <= high, 'Invalid ' + name);
    return value;
}
export function label(value, name) {
    assert(typeof value === 'string' && LABEL.test(value), 'Invalid ' + name);
    return value;
}
export function digest(value) {
    assert(typeof value === 'string' && HEX.test(value), 'Invalid SHA256');
    return value;
}
export function bool(value, name) {
    assert(typeof value === 'boolean', 'Invalid ' + name);
    return value;
}
export function region(value, frames) {
    object(value, 'region');
    integer(value.start, 0, frames - 1, 'region start');
    integer(value.stop, value.start + 1, frames, 'region stop');
    return {start: value.start, stop: value.stop};
}
export function clipStop(clip) {
    return clip.start + clip.source_stop - clip.source_start;
}
function mapNames(rows, check) {
    const result = new Map();
    for (const row of rows) {
        const copy = check(row);
        assert(!result.has(copy.name), 'Duplicate identity: ' + copy.name);
        result.set(copy.name, copy);
    }
    return result;
}
function curve(value, frames) {
    if (value === null) return null;
    object(value, 'automation');
    let previous = -1;
    const points = array(value.points, 1, 512, 'automation points').map(point => {
        object(point, 'gain point');
        const frame = integer(point.frame, previous + 1, frames - 1, 'gain frame');
        previous = frame;
        return {frame, value: finite(point.value, 0, 4, 'automation gain')};
    });
    return {points};
}
function asset(row, rate, channels) {
    object(row, 'asset');
    assert(row.sample_rate === rate, 'Source clock mismatch');
    return {name: label(row.name, 'asset name'), sample_rate: rate,
        channels: integer(row.channels, 1, channels, 'asset channels'),
        frames: integer(row.frames, 1, MAX_FRAMES, 'asset frames'),
        sha256: digest(row.sha256)};
}
function track(row, frames, channels) {
    object(row, 'track');
    return {name: label(row.name, 'track name'),
        gain: finite(row.gain, 0, 4, 'track gain'),
        pan: finite(row.pan, channels === 1 ? 0 : -1, channels === 1 ? 0 : 1, 'track pan'),
        mute: bool(row.mute, 'track mute'), curve: curve(row.curve, frames)};
}
function clip(row, tracks, assets, frames, channels) {
    object(row, 'clip');
    assert(tracks.has(row.track), 'Unknown clip track');
    const source = assets.get(row.source);
    assert(source, 'Unknown clip source');
    const start = integer(row.start, 0, frames - 1, 'clip start');
    const source_start = integer(row.source_start, 0, source.frames - 1, 'source start');
    const source_stop = integer(row.source_stop, source_start + 1, source.frames, 'source stop');
    const length = source_stop - source_start;
    assert(start + length <= frames, 'Clip exceeds timeline');
    const envelope_offset = integer(row.envelope_offset, 0, MAX_FRAMES - 1, 'envelope offset');
    const envelope_frames = row.envelope_frames === null ? null :
        integer(row.envelope_frames, length + envelope_offset, MAX_FRAMES, 'envelope frames');
    assert(envelope_frames !== null || envelope_offset === 0, 'Invalid implicit envelope');
    const extent = envelope_frames ?? length;
    const fade_in = integer(row.fade_in, 0, extent, 'fade in');
    const fade_out = integer(row.fade_out, 0, extent - fade_in, 'fade out');
    assert(['linear', 'equal-power', 'smoothstep'].includes(row.fade_shape), 'Invalid fade shape');
    const canPan = channels === 2 && source.channels === 1;
    return {name: label(row.name, 'clip name'), track: row.track, source: row.source,
        start, source_start, source_stop, gain: finite(row.gain, 0, 4, 'clip gain'),
        pan: finite(row.pan, canPan ? -1 : 0, canPan ? 1 : 0, 'clip pan'),
        reverse: bool(row.reverse, 'clip reverse'), fade_in, fade_out, fade_shape: row.fade_shape,
        curve: curve(row.curve, extent), envelope_offset, envelope_frames};
}
export function session(raw) {
    object(raw, 'clip session');
    assert(raw.format === 'sonumio-frame-clip-session-v1', 'Unknown session format');
    const rate = integer(raw.sample_rate, 8000, 192000, 'sample rate');
    const frames = integer(raw.frames, 1, MAX_FRAMES, 'session frames');
    const channels = integer(raw.channels, 1, 2, 'session channels');
    const assets = mapNames(array(raw.assets, 0, 64, 'assets'), row => asset(row, rate, channels));
    const tracks = mapNames(array(raw.tracks, 1, 32, 'tracks'), row => track(row, frames, channels));
    const clips = mapNames(array(raw.clips, 0, 4096, 'clips'), row => clip(row, tracks, assets, frames, channels));
    const points = [...tracks.values(), ...clips.values()].reduce((sum, row) => sum + (row.curve?.points.length ?? 0), 0);
    assert(points <= 8192, 'Excessive automation');
    const bytes = [...assets.values()].reduce((sum, row) => sum + row.frames * row.channels * 4, 0);
    assert(bytes <= 96 * 1024 * 1024, 'Excessive source bytes');
    return {format: raw.format, sample_rate: rate, frames, channels,
        assets: [...assets.values()], tracks: [...tracks.values()], clips: [...clips.values()],
        master_gain: finite(raw.master_gain, 0, 4, 'master gain')};
}
function freeze(value) {
    if (value !== null && typeof value === 'object') {
        for (const nested of Object.values(value)) freeze(nested);
        Object.freeze(value);
    }
    return value;
}
export function snapshot(raw, token = undefined) {
    object(raw, 'session response');
    assert(raw.protocol === 'sonumio-clip-studio-session-v1' && raw.ephemeral === true, 'Wrong studio protocol');
    const model = session(raw.session);
    assert(raw.sample_rate === model.sample_rate && raw.frames === model.frames &&
        raw.channels === model.channels, 'Session summary clock mismatch');
    assert(raw.assets === model.assets.length && raw.tracks === model.tracks.length &&
        raw.clips === model.clips.length, 'Session summary count mismatch');
    return freeze({session_token: digest(token ?? raw.session_token),
        archive_sha256: digest(raw.archive_sha256), session_sha256: digest(raw.session_sha256),
        archive_bytes: integer(raw.archive_bytes, 1, MAX_ARCHIVE, 'archive bytes'),
        revision: integer(raw.revision, 0, Number.MAX_SAFE_INTEGER, 'revision'), session: model});
}
export function editPlan(current, operations) {
    array(operations, 1, 128, 'edit operations');
    for (const operation of operations) {
        object(operation, 'edit');
        label(operation.op, 'edit operation');
    }
    const raw = JSON.stringify({format: 'sonumio-frame-clip-edits-v1',
        expected_session_sha256: digest(current.session_sha256), operations});
    assert(new TextEncoder().encode(raw).length <= 1024 * 1024, 'Edit plan too large');
    return raw;
}
export function previewSpec(model, value, maxSeconds = 10) {
    const span = region(value, model.frames);
    assert(span.stop - span.start <= model.sample_rate * maxSeconds, 'Preview exceeds bounded duration');
    const track = value.track ?? null;
    assert(track === null || model.tracks.some(row => row.name === track), 'Unknown preview track');
    return {...span, track, gain: finite(value.gain ?? 1, 0, 1, 'preview gain'),
        bins: integer(value.bins ?? 256, 1, 1024, 'waveform bins')};
}
export function waveform(raw, expectedRegion, rate, channels) {
    object(raw, 'waveform');
    assert(raw.protocol === 'sonumio-waveform-envelope-v1' && raw.complete === true, 'Incomplete waveform');
    assert(raw.sample_rate === rate && raw.region?.start === expectedRegion.start &&
        raw.region?.stop === expectedRegion.stop, 'Waveform geometry mismatch');
    const count = integer(raw.bin_count, 1, 1024, 'bin count');
    let cursor = expectedRegion.start;
    const bins = array(raw.bins, count, count, 'waveform bins').map(bin => {
        object(bin, 'waveform bin');
        assert(bin.start_frame === cursor, 'Noncontiguous waveform');
        cursor = integer(bin.stop_frame, cursor + 1, expectedRegion.stop, 'bin stop');
        const rows = array(bin.channels, channels, channels, 'bin channels').map(row => {
            const minimum = finite(row.minimum, -1e12, 1e12, 'minimum');
            const maximum = finite(row.maximum, minimum, 1e12, 'maximum');
            return {minimum, maximum, peak: finite(row.peak, 0, 1e12, 'peak')};
        });
        return {start_frame: bin.start_frame, stop_frame: cursor, channels: rows};
    });
    assert(cursor === expectedRegion.stop, 'Incomplete waveform coverage');
    return freeze({sample_rate: rate, region: {...expectedRegion}, bins, channels});
}
export async function sha256(bytes, subtle = globalThis.crypto?.subtle) {
    assert(subtle && typeof subtle.digest === 'function', 'SHA256 requires a secure local browser context');
    assert(bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes), 'Expected binary bytes');
    const hash = new Uint8Array(await subtle.digest('SHA-256', bytes));
    return [...hash].map(byte => byte.toString(16).padStart(2, '0')).join('');
}
export function inspectPreviewWav(bytes, expected) {
    assert(bytes instanceof ArrayBuffer && bytes.byteLength >= 44, 'Truncated WAV');
    const view = new DataView(bytes);
    const tag = offset => String.fromCharCode(...new Uint8Array(bytes, offset, 4));
    assert(tag(0) === 'RIFF' && tag(8) === 'WAVE' && view.getUint32(4, true) + 8 === bytes.byteLength, 'Invalid WAV container');
    let fmt = null;
    let data = null;
    let offset = 12;
    while (offset < bytes.byteLength) {
        assert(offset + 8 <= bytes.byteLength, 'Truncated WAV chunk');
        const type = tag(offset);
        const length = view.getUint32(offset + 4, true);
        const start = offset + 8;
        const end = start + length;
        assert(end + (length % 2) <= bytes.byteLength, 'Truncated WAV payload');
        if (type === 'fmt ') {
            assert(fmt === null && length === 16 && view.getUint16(start, true) === 1, 'Invalid PCM format');
            fmt = {channels: view.getUint16(start + 2, true), rate: view.getUint32(start + 4, true),
                byteRate: view.getUint32(start + 8, true), align: view.getUint16(start + 12, true),
                bits: view.getUint16(start + 14, true)};
        } else if (type === 'data') {
            assert(data === null, 'Duplicate PCM data');
            data = length;
        }
        offset = end + (length % 2);
    }
    assert(fmt && data !== null && fmt.bits === 16 && fmt.channels === expected.channels &&
        fmt.rate === expected.rate && fmt.align === expected.channels * 2 &&
        fmt.byteRate === fmt.rate * fmt.align && data === expected.frames * fmt.align,
        'Unexpected preview PCM geometry');
    return {frames: expected.frames, sample_rate: fmt.rate, channels: fmt.channels};
}
