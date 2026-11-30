// Canvas rendering is independent of the server's audio processing.
import {clipStop} from './contract.mjs';
import {frameAt, xAt, laneLayout, visibleClips} from './editor.mjs';

export function prepareCanvas(canvas, cssWidth, cssHeight, ratio = globalThis.devicePixelRatio ?? 1) {
    ratio = Math.max(1, Math.min(3, ratio));
    canvas.width = Math.max(1, Math.floor(cssWidth * ratio));
    canvas.height = Math.max(1, Math.floor(cssHeight * ratio));
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    return ctx;
}

export function gridStep(span, width) {
    const ideal = (span.stop - span.start) / Math.max(1, width / 90);
    const magnitude = 10 ** Math.floor(Math.log10(Math.max(1, ideal)));
    return Math.max(1, [1, 2, 5, 10].map(n => n * magnitude).find(n => n >= ideal) ?? 10 * magnitude);
}

export function paintRuler(ctx, width, height, span, rate) {
    ctx.fillStyle = '#101c2b';
    ctx.fillRect(0, 0, width, height);
    const step = gridStep(span, width);
    ctx.font = '11px system-ui';
    for (let frame = Math.ceil(span.start / step) * step; frame <= span.stop; frame += step) {
        const x = xAt(frame, width, span);
        ctx.strokeStyle = '#43536a';
        ctx.beginPath();
        ctx.moveTo(x, height - 8);
        ctx.lineTo(x, height);
        ctx.stroke();
        ctx.fillStyle = '#b8c8dc';
        ctx.fillText((frame / rate).toFixed(3) + 's', x + 3, 14);
    }
}

export function timelineHeight(model, span) {
    return 26 + model.tracks.reduce((height, track) => {
        const count = laneLayout(visibleClips(model, span, track.name)).lanes;
        return height + 14 + Math.min(count, 8) * 27;
    }, 0);
}

export function paintTimeline(ctx, width, height, model, span, selected, playhead) {
    ctx.clearRect(0, 0, width, height);
    paintRuler(ctx, width, 26, span, model.sample_rate);
    const hit = [];
    let top = 26;
    model.tracks.forEach((track, trackIndex) => {
        const {lanes, rows} = laneLayout(visibleClips(model, span, track.name));
        const laneHeight = 27;
        const trackHeight = 14 + Math.min(lanes, 8) * laneHeight;
        ctx.fillStyle = trackIndex % 2 ? '#182535' : '#142131';
        ctx.fillRect(0, top, width, trackHeight);
        ctx.fillStyle = track.mute ? '#8592a4' : '#d9e7f4';
        ctx.font = '11px system-ui';
        ctx.fillText(track.name + (track.mute ? ' (muted)' : '') +
            (lanes > 8 ? ' (more layers in clip list)' : ''), 5, top + 11);
        for (const {clip, lane} of rows) {
            if (lane >= 8) continue;
            const x = Math.max(0, xAt(clip.start, width, span));
            const right = Math.min(width, xAt(clipStop(clip), width, span));
            const y = top + 14 + lane * laneHeight;
            const w = Math.max(1, right - x);
            ctx.fillStyle = clip.name === selected ? '#f5ba68' : track.mute ? '#586779' : '#438ca4';
            ctx.fillRect(x, y, w, 24);
            if (w > 12) {
                ctx.save();
                ctx.beginPath();
                ctx.rect(x + 2, y, Math.max(0, w - 4), 24);
                ctx.clip();
                ctx.fillStyle = '#10212a';
                ctx.fillText(clip.name + (clip.reverse ? ' ↔' : ''), x + 5, y + 16);
                ctx.restore();
            }
            hit.push({name: clip.name, x, y, width: w, height: 24});
        }
        top += trackHeight;
    });
    if (playhead >= span.start && playhead <= span.stop) {
        const x = xAt(playhead, width, span);
        ctx.strokeStyle = '#f5ba68';
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
    }
    return hit;
}

export function hitClip(rows, x, y) {
    return [...rows].reverse().find(row => x >= row.x && x < row.x + row.width &&
        y >= row.y && y < row.y + row.height)?.name ?? null;
}

export function pointerFrame(event, canvas, span) {
    const rect = canvas.getBoundingClientRect();
    return frameAt(event.clientX - rect.left, rect.width, span);
}

export function paintWaveform(ctx, width, height, report) {
    ctx.fillStyle = '#101c2b';
    ctx.fillRect(0, 0, width, height);
    const channelHeight = height / report.channels;
    const span = report.region;
    for (let channel = 0; channel < report.channels; channel++) {
        const center = (channel + .5) * channelHeight;
        ctx.strokeStyle = '#40536b';
        ctx.beginPath();
        ctx.moveTo(0, center);
        ctx.lineTo(width, center);
        ctx.stroke();
        for (const bin of report.bins) {
            const sample = bin.channels[channel];
            const x = xAt(bin.start_frame, width, span);
            const w = Math.max(1, xAt(bin.stop_frame, width, span) - x);
            const top = center - Math.max(-1, Math.min(1, sample.maximum)) * channelHeight * .45;
            const bottom = center - Math.max(-1, Math.min(1, sample.minimum)) * channelHeight * .45;
            ctx.fillStyle = sample.peak > 1 ? '#f5ba68' : '#6fc0bf';
            ctx.fillRect(x, top, w, Math.max(1, bottom - top));
        }
    }
}
