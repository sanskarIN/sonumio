import {array, finite, integer, assert, object} from './contract.mjs';
import {keyName,noteRect} from './editor.mjs';
export function drawPianoRoll(canvas,view,notes,selected,ppq){
    const ctx=canvas.getContext('2d');const w=canvas.width,h=canvas.height,g=52,t=24;
    ctx.clearRect(0,0,w,h);ctx.fillStyle='#111c2b';ctx.fillRect(0,0,w,h);
    ctx.font='12px system-ui';ctx.textBaseline='middle';
    const rowHeight=(h-t)/view.rows;
    for(let key=view.highKey;key>=view.lowKey;key--){
        const y=t+(view.highKey-key)*rowHeight;
        const black=[1,3,6,8,10].includes(key%12);
        ctx.fillStyle=black?'#172233':'#202e40';ctx.fillRect(g,y,w-g,rowHeight);
        ctx.fillStyle=black?'#28384d':'#e0e7ef';ctx.fillRect(0,y,g-1,rowHeight-1);
        ctx.fillStyle=black?'#e0e7ef':'#223047';ctx.fillText(keyName(key),5,y+rowHeight/2);
    }
    let step=ppq;
    while(view.span/step>80)step*=2;
    for(let tick=Math.ceil(view.start/step)*step;tick<view.stop;tick+=step){
        const x=g+(tick-view.start)*(w-g)/view.span;
        ctx.fillStyle='#435167';ctx.fillRect(x,t,1,h-t);
        ctx.fillStyle='#c8d6e4';ctx.fillText(String(tick),x+3,12);
    }
    for(const note of notes){
        const r=noteRect(note,view,w,h);if(!r)continue;
        ctx.fillStyle=note.name===selected?'#f2bb64':'#6ac3b2';ctx.fillRect(r.x,r.y,r.width,r.height);
        if(r.width>45&&r.height>12){ctx.save();ctx.beginPath();ctx.rect(r.x,r.y,r.width,r.height);ctx.clip();ctx.fillStyle='#102330';ctx.fillText(note.name,r.x+4,r.y+r.height/2);ctx.restore();}
    }
}
export function drawWaveform(canvas,report){
    object(report,'waveform');assert(report.protocol==='sonumio-waveform-envelope-v1','Unknown waveform format');
    const bins=array(report.bins,1024,'waveform bins',1);
    const channels=array(report.channels,2,'waveform channels',1).length;
    const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
    let peak=1;let expected=report.region.start;
    for(const bin of bins){
        assert(bin.start_frame===expected,'Noncontiguous waveform bins');
        expected=integer(bin.stop_frame,expected+1,report.region.stop,'waveform bin endpoint');
        assert(array(bin.channels,2,'bin channels',channels).length===channels,'Waveform channel mismatch');
        for(const ch of bin.channels){
            const lo=finite(ch.minimum,-3.5e38,3.5e38,'minimum PCM'),hi=finite(ch.maximum,lo,3.5e38,'maximum PCM');
            peak=Math.max(peak,Math.abs(lo),Math.abs(hi));
        }
    }
    assert(expected===report.region.stop,'Incomplete waveform');
    ctx.fillStyle='#111c2b';ctx.fillRect(0,0,w,h);
    for(let c=0;c<channels;c++){
        const mid=(c+.5)*h/channels,scale=h/channels*.44/peak;
        ctx.fillStyle='#435167';ctx.fillRect(0,mid,w,1);
        ctx.strokeStyle=c===0?'#69c9b5':'#8cb8f3';ctx.beginPath();
        for(let i=0;i<bins.length;i++){
            const x=(i+.5)*w/bins.length,ch=bins[i].channels[c];
            ctx.moveTo(x,mid-ch.maximum*scale);ctx.lineTo(x,mid-ch.minimum*scale);
        }
        ctx.stroke();
    }
    return peak;
}
export function drawOccupancy(canvas,report){
    const ticks=array(report.tick_bins,512,'tick occupancy',1),frames=array(report.frame_bins,512,'voice occupancy',1);
    const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
    ctx.fillStyle='#111c2b';ctx.fillRect(0,0,w,h);
    for(const [rows,y,color] of [[ticks,0,'#f2bb64'],[frames,h/2,'#6ac3b2']]){
        const max=Math.max(1,...rows.map(r=>integer(r.maximum_concurrency,0,4096,'concurrency')));
        ctx.fillStyle=color;
        rows.forEach((row,i)=>{const v=row.maximum_concurrency/max*(h/2-8);ctx.fillRect(i*w/rows.length,y+h/2-v,Math.max(1,w/rows.length-1),v);});
    }
}
