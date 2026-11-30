import {assert, digest, validateSummary, validatePreview, object} from './contract.mjs';
const ROOT = '/v1/instrument-studio';
const MAX_JSON = 8 * 1024 * 1024;
const MAX_ZIP = 32 * 1024 * 1024;
const MAX_WAV = 8 * 1024 * 1024;
export class StudioError extends Error {
    constructor(status, message) { super(message); this.status = status; }
}
async function readBounded(response, maximum) {
    const length = response.headers.get('content-length');
    if (length !== null) assert(/^\d+$/.test(length) && Number(length) <= maximum, 'Response exceeds byte limit');
    assert(response.body, 'Missing response body');
    const reader = response.body.getReader();
    const chunks = [];
    let count = 0;
    try {
        for (;;) {
            const {value, done} = await reader.read();
            if (done) break;
            count += value.byteLength;
            assert(count <= maximum, 'Response exceeds byte limit');
            chunks.push(value);
        }
        assert(length === null || count === Number(length), 'Incomplete response');
    } catch (error) { await reader.cancel().catch(() => {}); throw error; }
    finally { reader.releaseLock(); }
    const out = new Uint8Array(count);
    let offset = 0;
    for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.byteLength; }
    return out;
}
export async function sha256(bytes) {
    const hash = await globalThis.crypto.subtle.digest('SHA-256', bytes);
    return [...new Uint8Array(hash)].map(x => x.toString(16).padStart(2, '0')).join('');
}
function parseJson(bytes) { return JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(bytes)); }
function mediaType(response) { return (response.headers.get('content-type') ?? '').split(';')[0].trim(); }
export class StudioClient {
    #token = null;
    #model = null;
    #busy = false;
    constructor(fetcher = globalThis.fetch.bind(globalThis)) { this.fetcher = fetcher; }
    get model() { return this.#model; }
    get busy() { return this.#busy; }
    async #exclusive(callback) {
        assert(!this.#busy, 'Studio request already in progress');
        this.#busy = true;
        try { return await callback(); } finally { this.#busy = false; }
    }
    async #request(path, {method='GET', body, type, revision=true, session=true, signal, expected='application/json', maximum=MAX_JSON}={}) {
        const headers = {'X-Sonumio-Instrument-Client':'v1'};
        if (session) {
            assert(this.#token && this.#model, 'Open an instrument project first');
            headers['X-Sonumio-Instrument-Session'] = this.#token;
            if (revision) headers['X-Sonumio-Archive-Sha256'] = this.#model.summary.archive_sha256;
        }
        if (body !== undefined) headers['Content-Type'] = type ?? 'application/json';
        const r = await this.fetcher(ROOT + path, {method, body, headers, signal, cache:'no-store', credentials:'omit', redirect:'error'});
        if (!r.ok) {
            let detail = `Studio request failed (${r.status})`;
            try { const value = parseJson(await readBounded(r, 4096)); if (typeof value.detail==='string') detail=value.detail; } catch { /* bounded fallback */ }
            throw new StudioError(r.status, detail);
        }
        assert(mediaType(r) === expected, 'Unexpected response format');
        const bytes = await readBounded(r, maximum);
        return {bytes, headers:r.headers, json:expected==='application/json' ? parseJson(bytes) : null};
    }
    async open(blob, signal) {
        return this.#exclusive(async () => {
            assert(!this.#token, 'Close current session first');
            assert(blob instanceof Blob && blob.size>0 && blob.size<=16*1024*1024,'Instrument file exceeds 16 MiB upload budget');
            const r=await this.#request('/session',{method:'POST',body:blob,type:'application/zip',session:false,signal});
            this.#model=validateSummary(r.json,true);this.#token=r.json.session_token;
            return this.#model;
        });
    }
    async refresh(signal) {
        return this.#exclusive(async () => {
            const r=await this.#request('/session',{revision:false,signal});
            this.#model=validateSummary(r.json);return this.#model;
        });
    }
    async close(signal) {
        return this.#exclusive(async () => {
            if (!this.#token) return;
            try { await this.#request('/session',{method:'DELETE',revision:false,signal}); }
            catch (err) { if (!(err instanceof StudioError && err.status===404)) throw err; }
            this.#token=null;this.#model=null;
        });
    }
    abandon() { assert(!this.#busy,'Cannot abandon active request');this.#token=null;this.#model=null; }
    async edit(operations, signal) {
        return this.#exclusive(async () => {
            assert(this.#model,'Open project first');
            assert(Array.isArray(operations) && operations.length>=1 && operations.length<=128,'Invalid edit operation count');
            const old=this.#model.summary;
            const body=JSON.stringify({format:'sonumio-instrument-edits-v1',expected_sha256:old.project_sha256,operations});
            const r=await this.#request('/session/edit',{method:'POST',body,signal});
            const updated=validateSummary(r.json);
            assert(updated.summary.bank_sha256===old.bank_sha256 && updated.summary.revision>=old.revision && updated.summary.revision<=old.revision+1,'Unexpected edit revision or bank');
            this.#model=updated;return updated;
        });
    }
    async download(signal) {
        return this.#exclusive(async () => {
            const r=await this.#request('/session/archive',{expected:'application/zip',maximum:MAX_ZIP,signal});
            const wanted=this.#model.summary.archive_sha256;
            assert(r.headers.get('x-sonumio-archive-sha256')===wanted && await sha256(r.bytes)===wanted,'Downloaded archive digest mismatch');
            return new Blob([r.bytes],{type:'application/zip'});
        });
    }
    async preview(options, signal) {
        return this.#exclusive(async () => {
            const valid=validatePreview(this.#model,options);
            const r=await this.#request('/session/preview',{method:'POST',body:JSON.stringify(valid),expected:'audio/wav',maximum:MAX_WAV,signal});
            assert(r.headers.get('x-sonumio-archive-sha256')===this.#model.summary.archive_sha256,'Stale preview');
            assert(Number(r.headers.get('x-sonumio-frames'))===valid.stop-valid.start && Number(r.headers.get('x-sonumio-sample-rate'))===this.#model.clock.rate,'Preview geometry mismatch');
            const wanted=digest(r.headers.get('x-sonumio-wav-sha256'));
            assert(await sha256(r.bytes)===wanted,'Preview checksum mismatch');
            return new Blob([r.bytes],{type:'audio/wav'});
        });
    }
    async #report(path, data, signal) {
        return this.#exclusive(async () => {
            const r=await this.#request('/session/'+path,{method:'POST',body:JSON.stringify(data),signal});
            assert(object(r.json,'studio report').archive_sha256===this.#model.summary.archive_sha256,'Stale report');
            return r.json;
        });
    }
    waveform(options,signal) {return this.#report('waveform',validatePreview(this.#model,options),signal);}
    sourceWaveform(options,signal) {return this.#report('source-waveform',options,signal);}
    coverage(program,signal) {return this.#report('coverage',{program},signal);}
    analysis(bins,signal) {return this.#report('analysis',{bins},signal);}
}
