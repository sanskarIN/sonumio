import assert from 'node:assert/strict';
import {test} from 'node:test';
import {ClipStudioClient} from '../client.mjs';

test('successful WAV imports select exact assets and rejected imports keep the selection', async t => {
    const elements = new Map();
    const element = id => {
        if (!elements.has(id)) {
            elements.set(id, {
                id, value: '', dataset: {}, files: [], handlers: {},
                parentElement: {clientWidth: 320}, clientWidth: 320, style: {},
                addEventListener(type, handler) { this.handlers[type] = handler; },
                replaceChildren(...options) { this.value = this.id === 'source' ? '' : options[0]?.value ?? ''; },
                pause() {}, removeAttribute() {}, load() {},
                getContext() { return new Proxy({}, {get: () => () => {}}); },
            });
        }
        return elements.get(id);
    };
    globalThis.document = {
        getElementById: element, createElement: () => ({}), querySelectorAll: () => [],
    };
    globalThis.window = {addEventListener() {}};
    t.after(() => { delete globalThis.document; delete globalThis.window; });

    t.mock.method(ClipStudioClient.prototype, 'connect', async () => {});
    t.mock.method(ClipStudioClient.prototype, 'archive', async () => new ArrayBuffer(0));
    t.mock.method(ClipStudioClient.prototype, 'create', async function () {
        this.current = {revision: 0, archive_sha256: 'empty', session: {
            assets: [], clips: [], tracks: [], frames: 48000, sample_rate: 48000,
            channels: 2, master_gain: 1,
        }};
    });
    t.mock.method(ClipStudioClient.prototype, 'importWav', async function (file, name) {
        const current = this.current;
        if (file.frames === -1) return current; // Accepted no-op leaves the verified snapshot unchanged.
        if (!file.frames || current.session.assets.some(row => row.name === name)) {
            throw new Error('Rejected WAV');
        }
        this.current = {
            ...current, revision: current.revision + 1, archive_sha256: name,
            session: {...current.session, assets: [...current.session.assets, {
                name, frames: file.frames, sample_rate: 48000, channels: 1, sha256: 'a'.repeat(64),
            }]},
        };
        return this.current;
    });
    await import('../main.mjs');
    for (const [id, value] of [['rate', '48000'], ['duration', '1'], ['channels', '2']]) {
        element(id).value = value;
    }
    await element('create').handlers.click();
    const upload = async (name, frames) => {
        element('source-name').value = name;
        element('import').files = [{frames}];
        await element('import').handlers.change();
        // The DOM event does not await run(); drain its promise continuations.
        await new Promise(resolve => setImmediate(resolve));
    };
    const selected = (name, frames) => {
        assert.equal(element('source').value, name);
        assert.equal(element('source-start').value, 0);
        assert.equal(element('source-stop').value, frames);
        assert.equal(element('source-stop').max, frames);
        assert.equal(element('clip-name').value, name);
        assert.match(element('source-info').textContent, new RegExp('^' + frames + ' frames'));
    };
    await upload('first', 80);
    selected('first', 80);
    await upload('second', 160);
    selected('second', 160);
    await upload('first', -1);
    selected('second', 160);
    await upload('first', 100);
    assert.equal(element('status').dataset.error, 'true');
    selected('second', 160);
    await upload('broken', 0);
    assert.equal(element('status').dataset.error, 'true');
    selected('second', 160);
});
