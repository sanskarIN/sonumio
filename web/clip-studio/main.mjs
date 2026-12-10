// Standalone local workstation; all edits are explicit transactions.
import {ClipStudioClient, StudioHttpError} from './client.mjs';
import {assert, integer, finite, label, clipStop, region} from './contract.mjs';
import {ArchiveHistory, addClip, moveClip, splitClip, trimClip, patchClip,
    patchTrack, uniqueName, zoomRegion, panRegion, previewRegion} from './editor.mjs';
import {prepareCanvas, timelineHeight, paintTimeline, paintWaveform, hitClip, pointerFrame} from './plots.mjs';

const $ = id => document.getElementById(id);
const client = new ClipStudioClient();
const history = new ArchiveHistory();
const state = {
    connected: false, busy: false, span: null, playhead: 0, selected: null,
    hits: [], waveform: null, wav: null, playerUrl: null,
};
const model = () => client.current?.session;
const numeric = id => {
    assert($(id).value.trim() !== '', 'Enter a value for ' + id);
    return Number($(id).value);
};
const status = (message, error = false) => {
    $('status').textContent = message;
    $('status').dataset.error = String(error);
};

function setOptions(id, rows, preferred, emptyLabel = null) {
    const select = $(id);
    const old = preferred ?? select.value;
    const options = rows.map(row => {
        const option = document.createElement('option');
        option.value = row.name;
        option.textContent = row.name;
        return option;
    });
    if (emptyLabel !== null) {
        const option = document.createElement('option');
        option.value = '';
        option.textContent = emptyLabel;
        options.unshift(option);
    }
    select.replaceChildren(...options);
    if (options.some(option => option.value === old)) select.value = old;
}

function disposePreview() {
    $('player').pause();
    $('player').removeAttribute('src');
    $('player').load();
    if (state.playerUrl) URL.revokeObjectURL(state.playerUrl);
    state.playerUrl = null;
    state.wav = null;
}

function resetAnalysis() {
    disposePreview();
    state.waveform = null;
    $('wave-info').textContent = '';
    $('occupancy-info').textContent = '';
    paintMeasured();
}

function updateButtons() {
    const active = Boolean(model());
    $('workspace').hidden = !active;
    for (const node of document.querySelectorAll('button, input, select')) {
        if (node.id === 'cancel') continue;
        node.disabled = state.busy || !state.connected;
    }
    $('cancel').disabled = !state.busy;
    for (const id of ['create', 'open', 'rate', 'duration', 'channels']) {
        $(id).disabled ||= active;
    }
    for (const node of document.querySelectorAll('[data-session]')) node.disabled ||= !active;
    $('undo').disabled ||= !history.undo.length;
    $('redo').disabled ||= !history.redo.length;
    $('save-wav').disabled ||= state.wav === null;
    $('clip-fields').disabled = state.busy || !state.selected;
    $('place').disabled ||= !model()?.assets.length;
    $('source-waveform').disabled ||= !model()?.assets.length;
    $('track-pan').disabled ||= model()?.channels !== 2;
    const selected = model()?.clips.find(clip => clip.name === state.selected);
    const source = model()?.assets.find(asset => asset.name === selected?.source);
    $('clip-pan').disabled ||= model()?.channels !== 2 || source?.channels !== 1;
}

function paintArrangement() {
    const current = model();
    if (!current || !state.span || $('workspace').hidden) return;
    const canvas = $('timeline');
    const width = Math.max(1, Math.min(1800, canvas.parentElement.clientWidth));
    const height = timelineHeight(current, state.span);
    // Cap backing pixels, retaining CSS coordinate geometry on dense projects.
    const ratio = Math.min(window.devicePixelRatio || 1, Math.sqrt(12000000 / (width * height)));
    const ctx = prepareCanvas(canvas, width, height, ratio);
    state.hits = paintTimeline(ctx, width, height, current, state.span, state.selected, state.playhead);
    $('view-info').textContent = 'Visible frames ' + state.span.start + '–' + state.span.stop +
        ' · playhead ' + state.playhead + ' (' + (state.playhead / current.sample_rate).toFixed(3) + ' s)';
}

function paintMeasured() {
    const canvas = $('waveform');
    const width = Math.max(1, Math.min(1800, canvas.clientWidth));
    const ctx = prepareCanvas(canvas, width, 130);
    if (state.waveform) paintWaveform(ctx, width, 130, state.waveform);
    else ctx.clearRect(0, 0, width, 130);
}

function sourceFields() {
    const source = model()?.assets.find(asset => asset.name === $('source').value);
    if (!source) {
        $('source-info').textContent = 'Import a compatible WAV first.';
        return;
    }
    $('source-start').value = 0;
    $('source-stop').value = source.frames;
    $('source-stop').max = source.frames;
    $('source-info').textContent = source.frames + ' frames · ' + source.sample_rate + ' Hz · ' +
        source.channels + ' channels · SHA256 ' + source.sha256.slice(0, 12) + '…';
    $('clip-name').value = uniqueName(model().clips, source.name);
}

function trackFields() {
    const track = model()?.tracks.find(row => row.name === $('track').value);
    if (!track) return;
    $('track-gain').value = track.gain;
    $('track-pan').value = track.pan;
    $('track-mute').checked = track.mute;
}

function selectClip(name) {
    const clip = model()?.clips.find(row => row.name === name);
    state.selected = clip?.name ?? null;
    $('clip').value = state.selected ?? '';
    if (!clip) {
        $('clip-info').textContent = 'Select a clip in the timeline or list.';
    } else {
        $('clip-info').textContent = clip.track + ' · ' + clip.source + ' · ' +
            (clip.source_stop - clip.source_start) + ' frames · source ' + clip.source_start + '–' + clip.source_stop;
        $('move-start').value = clip.start;
        $('move-track').value = clip.track;
        $('trim-start').value = clip.start;
        $('trim-stop').value = clipStop(clip);
        $('split-frame').value = Math.floor((clip.start + clipStop(clip)) / 2);
        $('clip-gain').value = clip.gain;
        $('clip-pan').value = clip.pan;
        $('reverse').checked = clip.reverse;
    }
    updateButtons();
    paintArrangement();
}

function syncSession(fresh = false, preferredSource = null) {
    const current = model();
    if (!current) {
        $('session-info').textContent = 'No open session';
        state.span = null;
        state.selected = null;
        updateButtons();
        return;
    }
    if (fresh || !state.span) {
        state.span = {start: 0, stop: current.frames};
        state.playhead = 0;
        state.selected = null;
    } else {
        const length = Math.min(current.frames, state.span.stop - state.span.start);
        const start = Math.min(current.frames - length, state.span.start);
        state.span = {start, stop: start + length};
        state.playhead = Math.min(current.frames, state.playhead);
    }
    $('session-info').textContent = 'Revision ' + client.current.revision + ' · ' + current.sample_rate +
        ' Hz · ' + current.channels + ' channels · ' + current.frames + ' frames · ' +
        current.clips.length + ' clips · SHA256 ' + client.current.archive_sha256;
    setOptions('source', current.assets, preferredSource);
    for (const id of ['destination-track', 'track', 'move-track']) setOptions(id, current.tracks);
    setOptions('preview-track', current.tracks, null, 'Master mix');
    setOptions('clip', current.clips, state.selected);
    $('master').value = current.master_gain;
    $('track-name').value = uniqueName(current.tracks, 'track');
    $('source-name').value = uniqueName(current.assets, 'source');
    $('playhead').value = state.playhead;
    $('playhead').max = current.frames;
    $('place-start').value = Math.min(state.playhead, current.frames - 1);
    const span = previewRegion(current, state.playhead);
    $('preview-start').value = span.start;
    $('preview-stop').value = span.stop;
    updateButtons();
    sourceFields();
    trackFields();
    selectClip(state.selected);
    paintMeasured();
}

async function run(task, description) {
    if (state.busy) return;
    state.busy = true;
    updateButtons();
    status(description);
    try {
        await task();
        status('Completed. Export the session to keep the current revision.');
    } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        status(message + (error instanceof StudioHttpError && error.status === 409 ?
            ' — Refresh before making another edit.' : ''), true);
    } finally {
        state.busy = false;
        updateButtons();
    }
}

async function mutate(task, preferredSource = null) {
    const before = {bytes: await client.archive(), digest: client.current.archive_sha256};
    await task();
    const changed = before.digest !== client.current.archive_sha256;
    if (changed) {
        history.record(before);
        resetAnalysis();
    }
    syncSession(false, changed ? preferredSource : null);
}

function listen(id, task, description) {
    $(id).addEventListener('click', () => run(task, description));
}
function editOne(makeOperation, description) {
    return () => mutate(() => client.edit([makeOperation(model())]));
}

function download(bytes, mime, filename) {
    const url = URL.createObjectURL(new Blob([bytes], {type: mime}));
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

listen('create', async () => {
    const rate = integer(numeric('rate'), 8000, 192000, 'sample rate');
    const seconds = finite(numeric('duration'), .01, 120, 'duration');
    await client.create({sample_rate: rate, frames: Math.round(rate * seconds), channels: numeric('channels')});
    history.clear();
    resetAnalysis();
    syncSession(true);
}, 'Creating an empty local session…');

$('open').addEventListener('change', () => {
    const file = $('open').files[0];
    $('open').value = '';
    if (!file) return;
    run(async () => {
        await client.open(file);
        history.clear();
        resetAnalysis();
        syncSession(true);
    }, 'Verifying project archive…');
});

$('import').addEventListener('change', () => {
    const file = $('import').files[0];
    $('import').value = '';
    if (!file) return;
    const name = $('source-name').value;
    run(() => mutate(() => client.importWav(file, name), name), 'Verifying and importing local PCM…');
});

listen('save', async () => download(await client.archive(), 'application/zip', 'clip-session.zip'), 'Exporting verified ZIP…');
listen('close', async () => {
    await client.close();
    history.clear();
    resetAnalysis();
    syncSession();
}, 'Closing temporary session…');
listen('refresh', async () => {
    const before = client.current.archive_sha256;
    await client.refresh();
    if (before !== client.current.archive_sha256) {
        history.clear();
        resetAnalysis();
    }
    syncSession();
}, 'Refreshing revision…');
$('cancel').addEventListener('click', () => {
    client.cancel();
    status('Cancellation requested. Refresh if an edit may have reached the server.');
});
$('source').addEventListener('change', sourceFields);
$('track').addEventListener('change', trackFields);
$('clip').addEventListener('change', () => selectClip($('clip').value));

listen('place', editOne(current => addClip(current, {
    name: $('clip-name').value, track: $('destination-track').value, source: $('source').value,
    start: numeric('place-start'), source_start: numeric('source-start'), source_stop: numeric('source-stop'),
})), 'Placing source interval…');
listen('add-track', editOne(() => ({op: 'add-track', track: {name: label($('track-name').value, 'track name')}})), 'Adding track…');
listen('apply-track', editOne(current => patchTrack(current, $('track').value, {
    gain: numeric('track-gain'), pan: numeric('track-pan'), mute: $('track-mute').checked,
})), 'Updating track…');
listen('apply-master', editOne(() => ({op: 'master-gain', gain: finite(numeric('master'), 0, 4, 'master gain')})), 'Updating master…');
listen('move', editOne(current => moveClip(current, state.selected, numeric('move-start'), $('move-track').value)), 'Moving clip…');
listen('split', editOne(current => splitClip(current, state.selected, numeric('split-frame'),
    uniqueName(current.clips, state.selected.slice(0, 58) + '-part'))), 'Splitting clip…');
listen('trim', editOne(current => trimClip(current, state.selected, numeric('trim-start'), numeric('trim-stop'))), 'Trimming clip…');
listen('apply-clip', editOne(current => patchClip(current, state.selected, {
    gain: numeric('clip-gain'), pan: numeric('clip-pan'), reverse: $('reverse').checked,
})), 'Updating clip settings…');
listen('duplicate', editOne(current => ({
    op: 'duplicate-clip', name: state.selected, destination: uniqueName(current.clips, state.selected.slice(0, 58) + '-copy'),
    start: state.playhead,
})), 'Duplicating clip…');
listen('delete', editOne(() => ({op: 'delete-clip', name: state.selected})), 'Deleting selected clip reference…');

for (const direction of ['undo', 'redo']) {
    listen(direction, async () => {
        await history.travel(direction, client);
        resetAnalysis();
        syncSession();
    }, 'Restoring verified ' + direction + ' revision…');
}

function adjustView(operation) {
    if (!state.busy && model()) {
        state.span = operation();
        paintArrangement();
    }
}
$('zoom-in').addEventListener('click', () => adjustView(() =>
    zoomRegion(model(), state.span, .5, Math.max(state.span.start, Math.min(state.span.stop, state.playhead)))));
$('zoom-out').addEventListener('click', () => adjustView(() =>
    zoomRegion(model(), state.span, 2, Math.max(state.span.start, Math.min(state.span.stop, state.playhead)))));
$('pan-left').addEventListener('click', () => adjustView(() =>
    panRegion(model(), state.span, -Math.ceil((state.span.stop - state.span.start) / 2))));
$('pan-right').addEventListener('click', () => adjustView(() =>
    panRegion(model(), state.span, Math.ceil((state.span.stop - state.span.start) / 2))));
$('fit').addEventListener('click', () => adjustView(() => ({start: 0, stop: model().frames})));

function setPlayhead(frame) {
    state.playhead = integer(frame, 0, model().frames, 'playhead');
    $('playhead').value = state.playhead;
    $('place-start').value = Math.min(state.playhead, model().frames - 1);
    paintArrangement();
}
$('playhead').addEventListener('change', () => {
    try {
        setPlayhead(numeric('playhead'));
    } catch (error) {
        $('playhead').value = state.playhead;
        status(error.message, true);
    }
});
$('timeline').addEventListener('click', event => {
    if (state.busy || !state.span) return;
    const canvas = $('timeline');
    const rect = canvas.getBoundingClientRect();
    setPlayhead(pointerFrame(event, canvas, state.span));
    const selected = hitClip(state.hits, event.clientX - rect.left, event.clientY - rect.top);
    if (selected) selectClip(selected);
});

function previewOptions() {
    return {start: numeric('preview-start'), stop: numeric('preview-stop'),
        track: $('preview-track').value || null, gain: numeric('preview-gain'), bins: 256};
}
$('preview-playhead').addEventListener('click', () => {
    if (!model()) return;
    const span = previewRegion(model(), state.playhead);
    $('preview-start').value = span.start;
    $('preview-stop').value = span.stop;
});
listen('render', async () => {
    const bytes = await client.preview(previewOptions());
    disposePreview();
    state.wav = bytes;
    state.playerUrl = URL.createObjectURL(new Blob([bytes], {type: 'audio/wav'}));
    $('player').src = state.playerUrl;
    // Playback is deliberate: the user must press the native Play button.
}, 'Rendering bounded preview WAV…');
listen('measure', async () => {
    state.waveform = await client.measure(previewOptions());
    $('wave-info').textContent = 'Rendered mix envelope · frames ' +
        state.waveform.region.start + '–' + state.waveform.region.stop;
    paintMeasured();
}, 'Measuring rendered waveform…');
listen('source-waveform', async () => {
    state.waveform = await client.sourceWaveform($('source').value,
        numeric('source-start'), numeric('source-stop'));
    $('wave-info').textContent = 'Source envelope · ' + $('source').value;
    paintMeasured();
}, 'Measuring source PCM…');
listen('occupancy', async () => {
    const report = await client.timeline(state.span.start, state.span.stop);
    $('occupancy-info').textContent = 'Authored coverage ' + report.authored.coverage_frames +
        ' frames · overlap ' + report.authored.overlap_frames + ' frames · peak voices ' +
        report.authored.peak_voices + ' · active coverage ' + report.active.coverage_frames + ' frames';
}, 'Inspecting visible authored intervals…');
$('save-wav').addEventListener('click', () => {
    if (state.wav) download(state.wav, 'audio/wav', 'clip-preview.wav');
});

window.addEventListener('resize', () => {
    paintArrangement();
    paintMeasured();
});
window.addEventListener('pagehide', () => {
    client.cancel();
    disposePreview();
    history.clear();
});

updateButtons();
try {
    await client.connect();
    state.connected = true;
    $('connection').textContent = 'Local server ready';
    status('Create a session or open a verified clip ZIP.');
} catch (error) {
    $('connection').textContent = 'Unavailable';
    status(error.message, true);
}
updateButtons();
