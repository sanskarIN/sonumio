import test from 'node:test';
import assert from 'node:assert/strict';
import {ClipStudioClient, StudioHttpError, boundedBytes} from '../client.mjs';
import {snapshot} from '../contract.mjs';
import {hash, token, initialDigest, responseSession, makeSession, jsonResponse, pcmWav, envelope} from './fixtures.mjs';

const prefix = '/v1/clip-studio';
function opened(fetcher, options = {}) {
    const client = new ClipStudioClient({fetcher, hash});
    client.current = snapshot(responseSession(makeSession(), options));
    return client;
}
function binary(bytes, headers = {}) {
    return new Response(bytes, {headers: {'content-length': String(bytes.byteLength), ...headers}});
}

test('connect uses fixed local path and refuses redirects', async () => {
    const client = new ClipStudioClient({hash, fetcher: async (url, init) => {
        assert.equal(url, prefix + '/capabilities');
        assert.equal(init.redirect, 'error');
        assert.equal(init.credentials, 'same-origin');
        assert.equal(init.headers['x-sonumio-clip-client'], 'v1');
        assert.equal(init.headers['x-sonumio-clip-session'], undefined);
        return jsonResponse({protocol: 'sonumio-clip-studio-v1', ephemeral: true,
            limits: {upload_bytes: 1024}, preview_seconds: 10});
    }});
    await client.connect();
    assert.equal(client.uploadLimit(), 1024);
});

test('opening verifies archive checksum before accepting token', async () => {
    const bytes = new Uint8Array([1, 2, 3]).buffer;
    const digest = await hash(bytes);
    const client = new ClipStudioClient({hash, fetcher: async (url, init) => {
        assert.equal(url, prefix + '/session');
        assert.equal(init.headers['content-type'], 'application/zip');
        assert.equal(init.headers['x-sonumio-archive-sha256'], digest);
        assert.deepEqual(init.body, bytes);
        return jsonResponse(responseSession(makeSession(), {archive_sha256: digest, archive_bytes: 3}), 201);
    }});
    const result = await client.open({size: 3, arrayBuffer: async () => bytes});
    assert.equal(result.session_token, token);
    assert.equal(result.archive_sha256, digest);
    await assert.rejects(client.open({size: 3, arrayBuffer: async () => bytes}), /Close/);
});

test('edit uses expected digest and counter and validates receipt', async () => {
    const after = makeSession();
    after.master_gain = .5;
    const client = opened(async (url, init) => {
        assert.equal(url, prefix + '/session/edit');
        assert.equal(init.headers['x-sonumio-clip-session'], token);
        assert.equal(init.headers['x-sonumio-revision'], '0');
        assert.equal(init.headers['x-sonumio-archive-sha256'], initialDigest);
        const plan = JSON.parse(init.body);
        const next = responseSession(after, {revision: 1, archive_sha256: 'f'.repeat(64),
            session_sha256: 'e'.repeat(64)});
        return jsonResponse({...next, edit: {initial_sha256: plan.expected_session_sha256,
            final_sha256: next.session_sha256, operations: [{}]}});
    });
    const result = await client.edit([{op: 'master-gain', gain: .5}]);
    assert.equal(result.revision, 1);
    assert.equal(result.session.master_gain, .5);
});

test('failed or malformed edits do not publish local state', async () => {
    const client = opened(async () => jsonResponse({detail: 'stale'}, 409));
    const before = client.current;
    await assert.rejects(client.edit([{op: 'master-gain', gain: .5}]),
        error => error instanceof StudioHttpError && error.status === 409);
    assert.equal(client.current, before);
    client.fetcher = async () => jsonResponse(responseSession(makeSession(), {revision: 8}));
    await assert.rejects(client.edit([{op: 'master-gain', gain: .5}]), /revision/);
    assert.equal(client.current, before);
    client.fetcher = async () => jsonResponse(responseSession());
    await assert.rejects(client.edit([{op: 'master-gain', gain: .5}]), /receipt/);
    assert.equal(client.current, before);
});

test('download verifies content rather than trusting server headers', async () => {
    const bytes = new Uint8Array([7, 9, 11]).buffer;
    const digest = await hash(bytes);
    const client = opened(async () => binary(bytes, {'x-sonumio-archive-sha256': digest}),
        {archive_sha256: digest, archive_bytes: 3});
    assert.deepEqual(await client.archive(), bytes);
    client.fetcher = async () => binary(new Uint8Array([7, 9, 12]), {'x-sonumio-archive-sha256': digest});
    await assert.rejects(client.archive(), /checksum/);
});

test('preview verifies digest, headers and actual PCM geometry', async () => {
    const wav = pcmWav(20, 2, 8000);
    const digest = await hash(wav);
    const headers = {'x-sonumio-archive-sha256': initialDigest, 'x-sonumio-wav-sha256': digest,
        'x-sonumio-frames': '20', 'x-sonumio-sample-rate': '8000'};
    const client = opened(async (url, init) => {
        assert.equal(url, prefix + '/session/preview');
        assert.equal(JSON.parse(init.body).track, 'first');
        return binary(wav, headers);
    });
    assert.deepEqual(await client.preview({start: 10, stop: 30, track: 'first'}), wav);
    client.fetcher = async () => binary(wav, {...headers, 'x-sonumio-frames': '21'});
    await assert.rejects(client.preview({start: 10, stop: 30}), /geometry/);
    client.fetcher = async () => binary(wav, {...headers, 'x-sonumio-wav-sha256': '0'.repeat(64)});
    await assert.rejects(client.preview({start: 10, stop: 30}), /checksum/);
});

test('waveform rejects stale revision or source channel mismatch', async () => {
    const client = opened(async () => jsonResponse({archive_sha256: initialDigest,
        waveform: envelope(0, 40, 2)}));
    const result = await client.measure({start: 0, stop: 40});
    assert.equal(result.bins.length, 2);
    client.fetcher = async () => jsonResponse({archive_sha256: '0'.repeat(64), waveform: envelope(0, 40, 2)});
    await assert.rejects(client.measure({start: 0, stop: 40}), /Stale/);
    client.fetcher = async () => jsonResponse({archive_sha256: initialDigest, waveform: envelope(0, 40, 2)});
    await assert.rejects(client.sourceWaveform('tone', 0, 40), /channels/);
});

test('request admission allows cancellation but no overlapping fetches', async () => {
    const client = opened(async (_, init) => new Promise((resolve, reject) => {
        init.signal.addEventListener('abort', () => reject(new Error('aborted')), {once: true});
    }));
    const first = client.refresh();
    assert.equal(client.busy, true);
    await assert.rejects(client.refresh(), /already running/);
    client.cancel();
    await assert.rejects(first, /aborted/);
    assert.equal(client.busy, false);
});

test('bounded streaming rejects oversize and inconsistent lengths', async () => {
    const stream = new ReadableStream({start(controller) {
        controller.enqueue(new Uint8Array(8));
        controller.enqueue(new Uint8Array(8));
        controller.close();
    }});
    await assert.rejects(boundedBytes(new Response(stream), 12), /byte limit/);
    await assert.rejects(boundedBytes(new Response(new Uint8Array(4), {
        headers: {'content-length': '5'},
    }), 12), /Incomplete/);
});

test('close clears capability only after explicit acknowledgement', async () => {
    const client = opened(async (_, init) => {
        assert.equal(init.method, 'DELETE');
        return jsonResponse({closed: false});
    });
    await assert.rejects(client.close(), /unconfirmed/);
    assert.equal(client.current.session_token, token);
    client.fetcher = async () => jsonResponse({closed: true});
    await client.close();
    assert.equal(client.current, null);
});
