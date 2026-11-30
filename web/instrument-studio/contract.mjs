// Narrow, bounded browser display contracts. The Python server remains the
// authoritative project validator; no project seed is ever round-tripped.
export const MAX_TICKS = 10000000;
export const MAX_NOTES = 4096;
export const MAX_FRAMES = 23040000;
export const HEX = /^[0-9a-f]{64}$/;
export const LABEL = /^[A-Za-z0-9_.-]{1,64}$/;
export function assert(condition, message) {
    if (!condition) throw new Error(message);
}
export function integer(n, low, high, name) {
    assert(Number.isSafeInteger(n) && n >= low && n <= high, `Invalid ${name}`);
    return n;
}
export function finite(n, low, high, name) {
    assert(typeof n === 'number' && Number.isFinite(n) && n >= low && n <= high, `Invalid ${name}`);
    return n;
}
export function label(n, name) {
    assert(typeof n === 'string' && LABEL.test(n), `Invalid ${name}`);
    return n;
}
export function digest(n) {
    assert(typeof n === 'string' && HEX.test(n), 'Invalid SHA256');
    return n;
}
export function object(v, name) {
    assert(v !== null && typeof v === 'object' && !Array.isArray(v), `Invalid ${name}`);
    return v;
}
export function array(v, maximum, name, minimum = 0) {
    assert(Array.isArray(v) && v.length >= minimum && v.length <= maximum, `Invalid ${name}`);
    return v;
}
function unique(rows, key, name) {
    const result = new Map();
    for (const row of rows) {
        const id = key(row);
        assert(!result.has(id), `Duplicate ${name}`);
        result.set(id, row);
    }
    return result;
}
export function noteFields(note, parts, length) {
    object(note, 'note');
    label(note.name, 'note name');
    assert(parts.has(note.part), 'Unknown note part');
    integer(note.start_tick, 0, length - 1, 'start tick');
    integer(note.stop_tick, note.start_tick + 1, length, 'stop tick');
    integer(note.key, 0, 127, 'key');
    integer(note.key + parts.get(note.part).transpose, 0, 127, 'transposed key');
    integer(note.velocity, 1, 127, 'velocity');
    finite(note.gain, 0, 2, 'gain');
    finite(note.pan, -1, 1, 'pan');
    integer(note.chance_per_mille, 0, 1000, 'chance');
    return note;
}
function gcd(a, b) {
    while (b !== 0n) [a, b] = [b, a % b];
    return a;
}
function rational(n, d) {
    const divisor = gcd(n, d);
    return [n / divisor, d / divisor];
}
function add([a, b], [c, d]) {
    return rational(a * d + c * b, b * d);
}
export class Clock {
    constructor(tempo, rate, length) {
        object(tempo, 'tempo');
        this.ppq = integer(tempo.ppq, 1, 9600, 'PPQ');
        this.rate = integer(rate, 8000, 192000, 'sample rate');
        this.length = integer(length, 1, MAX_TICKS, 'score length');
        this.rows = [];
        let origin = [0n, 1n];
        let previous = null;
        for (const point of array(tempo.points, 256, 'tempo points', 1)) {
            object(point, 'tempo point');
            const tick = integer(point.tick, previous ? previous.tick + 1 : 0, previous ? length - 1 : 0, 'tempo tick');
            const bpm = integer(point.milli_bpm, 20000, 400000, 'tempo milli-BPM');
            if (previous) origin = add(origin, [previous.slope[0] * BigInt(tick - previous.tick), previous.slope[1]]);
            const row = {tick, origin, slope: rational(BigInt(rate) * 60000n, BigInt(bpm) * BigInt(this.ppq))};
            this.rows.push(row);
            previous = row;
        }
    }
    frame(tick) {
        integer(tick, 0, this.length, 'clock tick');
        let low = 0, high = this.rows.length;
        while (low + 1 < high) {
            const mid = Math.floor((low + high) / 2);
            if (this.rows[mid].tick <= tick) low = mid; else high = mid;
        }
        const {origin, slope, tick: start} = this.rows[low];
        const [n, d] = add(origin, [slope[0] * BigInt(tick - start), slope[1]]);
        return integer(Number((2n * n + d) / (2n * d)), 0, MAX_FRAMES, 'rounded frame');
    }
    firstTick(frame) {
        integer(frame, 0, this.frame(this.length), 'target frame');
        let low = 0, high = this.length;
        while (low < high) {
            const mid = Math.floor((low + high) / 2);
            if (this.frame(mid) < frame) low = mid + 1; else high = mid;
        }
        return low;
    }
}
export function validateSummary(raw, tokenRequired = false) {
    object(raw, 'session');
    assert(raw.protocol === 'sonumio-instrument-studio-session-v1' && raw.ephemeral === true && raw.model_inference === false, 'Unsupported studio session');
    if (tokenRequired) digest(raw.session_token);
    for (const key of ['archive_sha256', 'project_sha256', 'bank_sha256', 'score_sha256']) digest(raw[key]);
    integer(raw.revision, 0, Number.MAX_SAFE_INTEGER, 'revision');
    integer(raw.archive_bytes, 1, 32 * 1024 * 1024, 'archive bytes');
    const p = object(raw.project, 'project');
    assert(p.format === 'sonumio-sample-instrument-project-v1', 'Unsupported project');
    const b = object(p.bank, 'bank'), s = object(p.score, 'score'), options = object(p.options, 'options');
    assert(b.format === 'sonumio-sample-instrument-bank-v1' && s.format === 'sonumio-sample-instrument-score-v1', 'Unsupported bank or score');
    const assets = unique(array(b.assets, 64, 'assets', 1), a => label(a.name, 'asset'), 'asset');
    for (const a of assets.values()) {
        digest(a.sha256); integer(a.frames, 1, MAX_FRAMES, 'asset frames');
        integer(a.channels, 1, 2, 'asset channels'); integer(a.sample_rate, 8000, 192000, 'asset rate');
    }
    const programs = unique(array(b.programs, 32, 'programs', 1), a => label(a.name, 'program'), 'program');
    for (const program of programs.values()) {
        unique(array(program.zones, 256, 'zones', 1), zone => {
            assert(assets.has(zone.source), 'Unknown zone source');
            integer(zone.start, 0, assets.get(zone.source).frames - 1, 'zone start');
            integer(zone.stop, zone.start + 1, assets.get(zone.source).frames, 'zone stop');
            return label(zone.name, 'zone');
        }, 'zone');
    }
    const parts = unique(array(s.parts, 32, 'parts', 1), part => {
        assert(programs.has(part.program), 'Unknown part program');
        integer(part.transpose, -48, 48, 'part transpose');
        return label(part.name, 'part');
    }, 'part');
    const length = integer(s.length_ticks, 1, MAX_TICKS, 'score length');
    const notes = unique(array(s.notes, MAX_NOTES, 'notes'), n => noteFields(n, parts, length).name, 'note');
    const clock = new Clock(s.tempo, options.sample_rate, length);
    integer(options.channels, 1, 2, 'channel count');
    const timeline = object(raw.timeline, 'timeline');
    assert(timeline.sample_rate === clock.rate && timeline.channels === options.channels, 'Timeline geometry mismatch');
    assert(timeline.body_frames === clock.frame(length), 'Timeline clock mismatch');
    integer(timeline.frames, timeline.body_frames, MAX_FRAMES, 'render frames');
    return {summary: raw, parts, programs, assets, notes, clock};
}
export function validatePreview(model, raw) {
    object(raw, 'preview');
    const max = model.summary.timeline.frames;
    const start = integer(raw.start, 0, max - 1, 'preview start');
    const stop = integer(raw.stop, start + 1, Math.min(max, start + model.clock.rate * 10), 'preview stop');
    const part = raw.part ?? null;
    assert(part === null || model.parts.has(part), 'Unknown preview part');
    return {start, stop, part, gain: finite(raw.gain, 0, 1, 'preview gain'), bins: integer(raw.bins ?? 256, 1, 1024, 'preview bins')};
}
