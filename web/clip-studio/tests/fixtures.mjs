import {createHash} from 'node:crypto';

export const hash = async bytes => createHash('sha256').update(new Uint8Array(bytes)).digest('hex');
export const token = 'a'.repeat(64);
export const initialDigest = 'b'.repeat(64);
export const manifestDigest = 'c'.repeat(64);

export function makeSession() {
    return {
        format: 'sonumio-frame-clip-session-v1',
        sample_rate: 8000,
        frames: 800,
        channels: 2,
        master_gain: 1,
        assets: [
            {name: 'tone', sample_rate: 8000, channels: 1, frames: 400, sha256: 'd'.repeat(64)},
            {name: 'stereo', sample_rate: 8000, channels: 2, frames: 200, sha256: 'e'.repeat(64)},
        ],
        tracks: [
            {name: 'first', gain: 1, pan: 0, mute: false, curve: null},
            {name: 'second', gain: .75, pan: -.25, mute: false, curve: null},
        ],
        clips: [
            {name: 'a', source: 'tone', track: 'first', start: 30, source_start: 10, source_stop: 110,
                gain: 1, pan: 0, reverse: false, fade_in: 10, fade_out: 5, fade_shape: 'linear',
                curve: null, envelope_offset: 0, envelope_frames: null},
            {name: 'b', source: 'tone', track: 'first', start: 80, source_start: 0, source_stop: 50,
                gain: .5, pan: .25, reverse: true, fade_in: 0, fade_out: 0, fade_shape: 'equal-power',
                curve: {points: [{frame: 0, value: .5}, {frame: 49, value: 1}]},
                envelope_offset: 0, envelope_frames: null},
            {name: 'c', source: 'stereo', track: 'second', start: 200, source_start: 50, source_stop: 150,
                gain: 1, pan: 0, reverse: false, fade_in: 0, fade_out: 0, fade_shape: 'smoothstep',
                curve: null, envelope_offset: 0, envelope_frames: null},
        ],
    };
}

export function responseSession(model = makeSession(), options = {}) {
    return {
        protocol: 'sonumio-clip-studio-session-v1',
        ephemeral: true,
        session_token: token,
        archive_sha256: initialDigest,
        session_sha256: manifestDigest,
        archive_bytes: 128,
        revision: 0,
        sample_rate: model.sample_rate,
        channels: model.channels,
        frames: model.frames,
        tracks: model.tracks.length,
        assets: model.assets.length,
        clips: model.clips.length,
        session: model,
        ...options,
    };
}

export function jsonResponse(body, status = 200) {
    const text = JSON.stringify(body);
    return new Response(text, {status, headers: {'content-type': 'application/json',
        'content-length': String(new TextEncoder().encode(text).length)}});
}

export function pcmWav(frames, channels, rate) {
    const size = frames * channels * 2;
    const buffer = new ArrayBuffer(44 + size);
    const view = new DataView(buffer);
    const write = (offset, tag) => {
        for (let index = 0; index < tag.length; index++) {
            view.setUint8(offset + index, tag.charCodeAt(index));
        }
    };
    write(0, 'RIFF');
    view.setUint32(4, 36 + size, true);
    write(8, 'WAVE');
    write(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, channels, true);
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * channels * 2, true);
    view.setUint16(32, channels * 2, true);
    view.setUint16(34, 16, true);
    write(36, 'data');
    view.setUint32(40, size, true);
    return buffer;
}

export function envelope(start, stop, channels) {
    const middle = Math.floor((start + stop) / 2);
    const row = (a, b) => ({
        start_frame: a, stop_frame: b,
        channels: Array.from({length: channels}, () => ({minimum: -.25, maximum: .5, peak: .5})),
    });
    return {protocol: 'sonumio-waveform-envelope-v1', complete: true,
        sample_rate: 8000, region: {start, stop}, bin_count: 2,
        bins: [row(start, middle), row(middle, stop)]};
}
