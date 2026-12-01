// Local-only transport. No persistent credentials, implicit retries or redirects.
import {
    assert, digest, integer, label, sha256, snapshot, editPlan, previewSpec,
    inspectPreviewWav, waveform, MAX_ARCHIVE,
} from './contract.mjs';

const PREFIX = '/v1/clip-studio';
const MAX_JSON = 12 * 1024 * 1024;

export class StudioHttpError extends Error {
    constructor(status, message) {
        super(message);
        this.status = status;
    }
}

export async function boundedBytes(response, maximum) {
    const rawLength = response.headers.get('content-length');
    if (rawLength !== null) {
        assert(/^[0-9]{1,10}$/.test(rawLength), 'Invalid response length');
        integer(Number(rawLength), 0, maximum, 'response size');
    }
    if (!response.body?.getReader) {
        const bytes = await response.arrayBuffer();
        assert(bytes.byteLength <= maximum, 'Response exceeds byte limit');
        assert(rawLength === null || bytes.byteLength === Number(rawLength), 'Incomplete response');
        return bytes;
    }
    const reader = response.body.getReader();
    const chunks = [];
    let size = 0;
    try {
        while (true) {
            const {value, done} = await reader.read();
            if (done) break;
            size += value.byteLength;
            assert(size <= maximum, 'Response exceeds byte limit');
            chunks.push(value);
        }
    } catch (error) {
        await reader.cancel().catch(() => {});
        throw error;
    } finally {
        reader.releaseLock();
    }
    assert(rawLength === null || size === Number(rawLength), 'Incomplete response');
    const output = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
        output.set(chunk, offset);
        offset += chunk.byteLength;
    }
    return output.buffer;
}

async function json(response, maximum = MAX_JSON) {
    const bytes = await boundedBytes(response, maximum);
    return JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(bytes));
}

export class ClipStudioClient {
    constructor({fetcher = globalThis.fetch.bind(globalThis), hash = sha256} = {}) {
        this.fetcher = fetcher;
        this.hash = hash;
        this.current = null;
        this.pending = null;
        this.capabilities = null;
    }

    get busy() {
        return this.pending !== null;
    }

    async exclusive(task) {
        assert(!this.busy, 'A studio request is already running');
        const controller = new AbortController();
        this.pending = controller;
        try {
            return await task(controller.signal);
        } finally {
            this.pending = null;
        }
    }

    cancel() {
        this.pending?.abort();
    }

    async request(path, signal, {method = 'GET', body, media, headers = {}, guarded = true} = {}) {
        assert(path.startsWith('/') && !path.includes('..') && !path.includes('?'), 'Invalid request path');
        const requestHeaders = {'x-sonumio-clip-client': 'v1', ...headers};
        if (guarded) {
            assert(this.current !== null, 'Open a clip session first');
            requestHeaders['x-sonumio-clip-session'] = this.current.session_token;
            requestHeaders['x-sonumio-archive-sha256'] = this.current.archive_sha256;
            requestHeaders['x-sonumio-revision'] = String(this.current.revision);
        }
        if (media) requestHeaders['content-type'] = media;
        const response = await this.fetcher(PREFIX + path, {
            method, body, signal, headers: requestHeaders,
            credentials: 'same-origin', redirect: 'error', cache: 'no-store',
        });
        if (!response.ok) {
            let message = 'Studio request failed (' + response.status + ')';
            try {
                const result = await json(response, 8192);
                if (typeof result.detail === 'string') message += ': ' + result.detail.slice(0, 512);
            } catch {}
            throw new StudioHttpError(response.status, message);
        }
        return response;
    }

    async connect() {
        return this.exclusive(async signal => {
            const response = await this.request('/capabilities', signal, {guarded: false});
            const data = await json(response, 8192);
            assert(data.protocol === 'sonumio-clip-studio-v1' && data.ephemeral === true, 'Not a local clip studio');
            integer(data.limits.upload_bytes, 1024, MAX_ARCHIVE, 'upload limit');
            integer(data.preview_seconds, 1, 10, 'preview limit');
            this.capabilities = data;
            return data;
        });
    }

    uploadLimit() {
        return this.capabilities?.limits.upload_bytes ?? MAX_ARCHIVE;
    }

    async open(file) {
        return this.exclusive(async signal => {
            assert(!this.current, 'Close the current session before opening another');
            integer(file.size, 1, this.uploadLimit(), 'archive size');
            const bytes = await file.arrayBuffer();
            assert(bytes.byteLength === file.size, 'Incomplete local archive');
            const expected = await this.hash(bytes);
            const response = await this.request('/session', signal, {
                method: 'POST', body: bytes, media: 'application/zip', guarded: false,
                headers: {'x-sonumio-archive-sha256': expected},
            });
            const next = snapshot(await json(response));
            assert(next.archive_sha256 === expected && next.revision === 0, 'Unexpected opened session');
            this.current = next;
            return next;
        });
    }

    async create(spec) {
        return this.exclusive(async signal => {
            assert(!this.current, 'Close the current session before creating another');
            const response = await this.request('/session/new', signal, {
                method: 'POST', body: JSON.stringify(spec), media: 'application/json', guarded: false,
            });
            const next = snapshot(await json(response));
            assert(next.revision === 0 && next.session.frames === spec.frames &&
                next.session.sample_rate === spec.sample_rate && next.session.channels === spec.channels,
                'Unexpected new session');
            this.current = next;
            return next;
        });
    }

    async refresh() {
        return this.exclusive(async signal => {
            const before = this.current;
            const response = await this.request('/session', signal);
            const next = snapshot(await json(response), before.session_token);
            assert(next.revision >= before.revision, 'Server revision moved backwards');
            this.current = next;
            return next;
        });
    }

    async close() {
        return this.exclusive(async signal => {
            const response = await this.request('/session', signal, {method: 'DELETE'});
            assert((await json(response, 1024)).closed === true, 'Session closure unconfirmed');
            this.current = null;
        });
    }

    async archive() {
        return this.exclusive(async signal => {
            const before = this.current;
            const response = await this.request('/session/archive', signal);
            const bytes = await boundedBytes(response, this.uploadLimit());
            assert(response.headers.get('x-sonumio-archive-sha256') === before.archive_sha256 &&
                await this.hash(bytes) === before.archive_sha256, 'Archive checksum mismatch');
            assert(bytes.byteLength === before.archive_bytes, 'Archive size mismatch');
            return bytes;
        });
    }

    async update(path, body, media, headers = {}, verify = () => {}) {
        return this.exclusive(async signal => {
            const before = this.current;
            assert(before, 'Open a session first');
            const response = await this.request(path, signal, {method: 'POST', body, media, headers});
            const raw = await json(response);
            const next = snapshot(raw, before.session_token);
            assert(next.revision === before.revision || next.revision === before.revision + 1, 'Unexpected edit revision');
            assert(next.revision !== before.revision || next.archive_sha256 === before.archive_sha256, 'Digest changed without revision');
            verify(raw, next, before);
            this.current = next;
            return next;
        });
    }

    async edit(operations) {
        assert(this.current, 'Open a session first');
        return this.update('/session/edit', editPlan(this.current, operations), 'application/json', {}, (raw, next, before) => {
            assert(raw.edit?.initial_sha256 === before.session_sha256 &&
                raw.edit?.final_sha256 === next.session_sha256 &&
                raw.edit?.operations?.length === operations.length, 'Edit receipt mismatch');
        });
    }

    async importWav(file, name) {
        label(name, 'source name');
        integer(file.size, 1, this.uploadLimit(), 'WAV bytes');
        const bytes = await file.arrayBuffer();
        assert(bytes.byteLength === file.size, 'Incomplete WAV');
        const expected = await this.hash(bytes);
        return this.update('/session/source', bytes, 'audio/wav',
            {'x-sonumio-source-name': name, 'x-sonumio-source-sha256': expected},
            (_, next) => assert(next.session.assets.some(asset => asset.name === name), 'Imported asset missing'));
    }

    async restore(bytes, expected) {
        digest(expected);
        assert(bytes instanceof ArrayBuffer && bytes.byteLength <= this.uploadLimit(), 'Invalid history archive');
        assert(await this.hash(bytes) === expected, 'History checksum mismatch');
        return this.update('/session/restore', bytes, 'application/zip',
            {'x-sonumio-restore-sha256': expected},
            (_, next) => assert(next.archive_sha256 === expected, 'Restoration checksum mismatch'));
    }

    async preview(value) {
        return this.exclusive(async signal => {
            const before = this.current;
            assert(before, 'Open a session first');
            const spec = previewSpec(before.session, value, this.capabilities?.preview_seconds);
            const response = await this.request('/session/preview', signal, {
                method: 'POST', media: 'application/json', body: JSON.stringify(spec),
            });
            const frames = spec.stop - spec.start;
            const bytes = await boundedBytes(response, frames * before.session.channels * 2 + 4096);
            assert(response.headers.get('x-sonumio-archive-sha256') === before.archive_sha256 &&
                await this.hash(bytes) === digest(response.headers.get('x-sonumio-wav-sha256')), 'Preview checksum mismatch');
            assert(response.headers.get('x-sonumio-frames') === String(frames) &&
                response.headers.get('x-sonumio-sample-rate') === String(before.session.sample_rate), 'Preview header geometry mismatch');
            inspectPreviewWav(bytes, {frames, rate: before.session.sample_rate, channels: before.session.channels});
            return bytes;
        });
    }

    async measure(value) {
        return this.exclusive(async signal => {
            const before = this.current;
            assert(before, 'Open a session first');
            const spec = previewSpec(before.session, value, this.capabilities?.preview_seconds);
            const response = await this.request('/session/waveform', signal, {
                method: 'POST', media: 'application/json', body: JSON.stringify(spec),
            });
            const data = await json(response);
            assert(data.archive_sha256 === before.archive_sha256, 'Stale waveform');
            return waveform(data.waveform, {start: spec.start, stop: spec.stop},
                before.session.sample_rate, before.session.channels);
        });
    }

    async sourceWaveform(name, start, stop, bins = 256) {
        return this.exclusive(async signal => {
            const before = this.current;
            assert(before, 'Open a session first');
            const source = before.session.assets.find(asset => asset.name === name);
            assert(source, 'Unknown source');
            integer(start, 0, source.frames - 1, 'source start');
            integer(stop, start + 1, Math.min(source.frames, start + source.sample_rate * 10), 'source stop');
            integer(bins, 1, 1024, 'source bins');
            const response = await this.request('/session/source-waveform', signal, {
                method: 'POST', media: 'application/json', body: JSON.stringify({source: name, start, stop, bins}),
            });
            const data = await json(response);
            assert(data.archive_sha256 === before.archive_sha256, 'Stale source waveform');
            return waveform(data.waveform, {start, stop}, source.sample_rate, source.channels);
        });
    }

    async timeline(start, stop) {
        return this.exclusive(async signal => {
            const response = await this.request('/session/timeline', signal, {
                method: 'POST', media: 'application/json', body: JSON.stringify({start, stop}),
            });
            const data = await json(response);
            assert(data.archive_sha256 === this.current.archive_sha256, 'Stale timeline report');
            assert(data.timeline?.region?.start === start && data.timeline?.region?.stop === stop, 'Timeline report mismatch');
            return data.timeline;
        });
    }
}
