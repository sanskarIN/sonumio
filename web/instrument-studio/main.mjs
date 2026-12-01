import {StudioClient,StudioError} from './client.mjs';
import {assert,integer} from './contract.mjs';
import {addNote,updateNote,deleteNotes,newNoteName,filterNotes,viewport,locationAt,hitNote,keyName,quantizePosition,EditHistory} from './editor.mjs';
import {drawPianoRoll,drawWaveform,drawOccupancy} from './plots.mjs';
const $=id=>document.getElementById(id);
const client=new StudioClient(),history=new EditHistory();
let selected=null,view=null,controller=null,objectUrl=null;
const noteInputs={name:'note-name',part:'note-part',start_tick:'note-start',stop_tick:'note-stop',key:'note-key',velocity:'note-velocity',gain:'note-gain',pan:'note-pan',chance_per_mille:'note-chance'};
function value(id){return $(id).value;}
function number(id){const v=value(id);assert(v.trim()!=='',`Missing ${id}`);return Number(v);}
function message(text){$('status').textContent=text;}
function error(text){$('error').hidden=!text;$('error').textContent=text;}
function options(id,values){const element=$(id),previous=element.value;element.replaceChildren();for(const [v,l] of values){const row=document.createElement('option');row.value=v;row.textContent=l;element.append(row);}if(values.some(([v])=>v===previous))element.value=previous;}
function metrics(id,rows){const target=$(id);target.replaceChildren();for(const [label,v] of rows){const group=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=label;dd.textContent=String(v);group.append(dt,dd);target.append(group);}}
function clearCanvas(id){const c=$(id);c.getContext('2d').clearRect(0,0,c.width,c.height);}
function releaseAudio(){const player=$('player');player.pause();player.removeAttribute('src');player.load();if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=null;}
function clearReports(){releaseAudio();clearCanvas('wave');clearCanvas('occupancy');$('wave-info').textContent='';metrics('bank-info',[]);metrics('analysis-info',[]);}
function controls(){const busy=!!controller,opened=!!client.model;
    $('open').disabled=busy||opened;$('archive-file').disabled=busy||opened;$('cancel').disabled=!busy;
    for(const b of document.querySelectorAll('[data-session]'))b.disabled=busy||!opened;
    $('undo').disabled=busy||!opened||!history.canUndo;$('redo').disabled=busy||!opened||!history.canRedo;
    $('delete-note').disabled=busy||!opened||!selected;$('preview-selection').disabled=busy||!opened||!selected;
    for(const id of Object.values(noteInputs))$(id).disabled=busy||!opened;
    $('note-name').readOnly=!!selected;
}
async function run(label,action){
    if(controller)return;
    const active=new AbortController();controller=active;error('');message(label);controls();
    try{await action(active.signal);active.signal.throwIfAborted();}
    catch(e){
        if(active.signal.aborted){message('Request cancelled. If an edit was submitted, refresh to check the current revision.');history.clear();}
        else if(e instanceof StudioError&&e.status===409){error(`${e.message}. Refresh before editing again.`);history.clear();}
        else if(e instanceof StudioError&&e.status===404){client.abandon();history.clear();showModel();error('Session expired or closed. Reopen a saved archive.');}
        else{error(e instanceof Error?e.message:'Studio request failed');message('Request failed.');}
    }finally{if(controller===active)controller=null;controls();}
}
function setFields(note){for(const [key,id] of Object.entries(noteInputs))$(id).value=String(note[key]);$('note-name').readOnly=!!selected;}
function prepareNew(tick=0,key=60){const m=client.model;if(!m)return;selected=null;const part=value('part-filter')||m.parts.keys().next().value;const length=Math.max(1,Math.round(m.clock.ppq/4));const start=Math.min(m.clock.length-1,tick);setFields({name:newNoteName(m),part,start_tick:start,stop_tick:Math.min(m.clock.length,start+length),key,velocity:100,gain:1,pan:0,chance_per_mille:1000});renderNotes();controls();}
function selectNote(name){const m=client.model;const n=m.notes.get(name);if(!n)return;selected=name;setFields(n);renderNotes();controls();}
function viewFromFields(){const m=client.model;view=viewport(m,number('view-start'),number('view-span'),number('view-key'),24);}
function renderNotes(){const m=client.model;if(!m||!view)return;const rows=filterNotes(m,value('part-filter'));
    const body=$('notes');body.replaceChildren();
    for(const n of rows){const tr=document.createElement('tr');if(n.name===selected)tr.className='selected';
        const first=document.createElement('td'),btn=document.createElement('button');btn.textContent=n.name;btn.type='button';btn.addEventListener('click',()=>{if(!controller)selectNote(n.name);});first.append(btn);tr.append(first);
        for(const v of [n.part,n.start_tick,n.stop_tick,keyName(n.key),n.velocity]){const td=document.createElement('td');td.textContent=String(v);tr.append(td);}body.append(tr);
    }
    drawPianoRoll($('roll'),view,rows,selected,m.clock.ppq);
}
function renderZones(){const m=client.model;if(!m)return;const p=m.programs.get(value('program'));const body=$('zones');body.replaceChildren();if(!p)return;
    for(const z of p.zones){const tr=document.createElement('tr');for(const v of [z.name,z.source,z.root_note,`${z.key_low}–${z.key_high}`,`${z.velocity_low}–${z.velocity_high}`,`${z.start}–${z.stop}`,z.trigger]){const td=document.createElement('td');td.textContent=String(v);tr.append(td);}body.append(tr);}
}
function showModel(reset=false){const m=client.model;$('workspace').hidden=!m;clearReports();
    if(!m){selected=null;view=null;metrics('summary',[]);controls();return;}
    const s=m.summary,t=s.timeline;
    metrics('summary',[['Revision',s.revision],['Notes',m.notes.size],['Parts',m.parts.size],['Source assets',m.assets.size],['Sample rate',`${m.clock.rate} Hz`],['Frames',t.frames],['Archive bytes',s.archive_bytes],['SHA256',s.archive_sha256.slice(0,16)+'…']]);
    const parts=[...m.parts.keys()].map(n=>[n,n]);options('part-filter',[['','All parts'],...parts]);options('note-part',parts);options('preview-part',[['','Master'],...parts]);options('program',[...m.programs.keys()].map(n=>[n,n]));options('source',[...m.assets.keys()].map(n=>[n,n]));
    if(reset||!view){$('view-start').value='0';$('view-span').value=String(Math.min(m.clock.length,m.clock.ppq*8));$('view-key').value='48';$('grid').value=String(Math.max(1,Math.round(m.clock.ppq/4)));viewFromFields();$('preview-start').value='0';$('preview-stop').value=String(Math.min(t.frames,m.clock.rate*10));}
    else if(view.stop>m.clock.length){$('view-start').value='0';$('view-span').value=String(Math.min(view.span,m.clock.length));viewFromFields();}
    if(selected&&m.notes.has(selected))setFields(m.notes.get(selected));else prepareNew();renderNotes();renderZones();controls();
}
async function apply(operation,signal){const old=client.model;const result=await client.edit([operation],signal);history.record(old,operation,result);showModel();message(`Revision ${result.summary.revision} verified. Save ZIP to keep your changes.`);}
function sync(label,callback){if(controller)return;try{error('');callback();}catch(e){error(`${label}: ${e.message}`);}}
function previewOptions(){return {start:number('preview-start'),stop:number('preview-stop'),part:value('preview-part')||null,gain:number('preview-gain'),bins:256};}
function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('open').addEventListener('click',()=>run('Opening and verifying local archive…',async signal=>{const file=$('archive-file').files[0];assert(file,'Choose an archive first');await client.open(file,signal);history.clear();selected=null;showModel(true);message('Verified archive opened. This session is temporary.');}));
$('cancel').addEventListener('click',()=>controller?.abort());
$('close').addEventListener('click',()=>run('Closing session…',async signal=>{await client.close(signal);history.clear();showModel();message('Session closed. Choose a saved archive to continue.');}));
$('refresh').addEventListener('click',()=>run('Refreshing revision…',async signal=>{await client.refresh(signal);history.clear();showModel();message('Current verified revision loaded. Local undo history cleared.');}));
$('save').addEventListener('click',()=>run('Verifying archive download…',async signal=>{const blob=await client.download(signal);download(blob,`instrument-r${client.model.summary.revision}.zip`);message('Verified archive prepared for download.');}));
$('undo').addEventListener('click',()=>run('Applying inverse edit…',async signal=>{await history.undo(client,signal);showModel();message('Undo applied to current revision.');}));
$('redo').addEventListener('click',()=>run('Reapplying edit…',async signal=>{await history.redo(client,signal);showModel();message('Redo applied to current revision.');}));
$('new-note').addEventListener('click',()=>sync('New note',()=>prepareNew(view.start)));
$('part-filter').addEventListener('change',()=>sync('Filter',renderNotes));$('apply-view').addEventListener('click',()=>sync('View',()=>{viewFromFields();renderNotes();}));
$('roll').addEventListener('click',event=>sync('Piano roll',()=>{const canvas=$('roll'),rect=canvas.getBoundingClientRect(),x=(event.clientX-rect.left)*canvas.width/rect.width,y=(event.clientY-rect.top)*canvas.height/rect.height;const note=hitNote(filterNotes(client.model,value('part-filter')),view,x,y,canvas.width,canvas.height);if(note){selectNote(note.name);return;}const pos=locationAt(view,x,y,canvas.width,canvas.height);if(pos)prepareNew(quantizePosition(pos.tick,number('grid'),client.model.clock.length),pos.key);}));
$('note-form').addEventListener('submit',event=>{event.preventDefault();run('Validating note edit…',async signal=>{const fields=Object.fromEntries(Object.entries(noteInputs).map(([key,id])=>[key,key==='name'||key==='part'?value(id):number(id)]));const op=selected?updateNote(client.model,selected,fields):addNote(client.model,fields);if(!selected)selected=fields.name;await apply(op,signal);});});
$('delete-note').addEventListener('click',()=>run('Removing selected note…',async signal=>{const op=deleteNotes(client.model,[selected]);await apply(op,signal);}));
$('preview-selection').addEventListener('click',()=>sync('Preview region',()=>{const m=client.model,n=m.notes.get(selected);assert(n,'Select a note first');const start=m.clock.frame(n.start_tick);const stop=Math.min(m.summary.timeline.frames,start+m.clock.rate*10,Math.max(start+1,m.clock.frame(n.stop_tick)));$('preview-start').value=String(start);$('preview-stop').value=String(stop);$('preview-part').value=n.part;}));
$('preview').addEventListener('click',()=>run('Rendering local PCM preview…',async signal=>{const blob=await client.preview(previewOptions(),signal);releaseAudio();objectUrl=URL.createObjectURL(blob);$('player').src=objectUrl;message('Verified preview ready. Use the audio player to listen.');}));
$('waveform').addEventListener('click',()=>run('Measuring preview waveform…',async signal=>{const r=await client.waveform(previewOptions(),signal);const peak=drawWaveform($('wave'),r.waveform);$('wave-info').textContent=`Preview PCM envelope · visual scale ±${peak.toFixed(3)} · ${r.waveform.bin_count} bins`;message('Preview waveform verified.');}));
$('program').addEventListener('change',()=>sync('Program',renderZones));
$('coverage').addEventListener('click',()=>run('Analyzing program zone coverage…',async signal=>{const r=(await client.coverage(value('program'),signal)).coverage;metrics('bank-info',[['Covered cells',r.covered_cells],['Gaps',r.gap_cells],['Layered cells',r.layered_cells],['Alternate cells',r.alternate_cells],['Maximum layers',r.max_sounding_layers]]);message('Program coverage measured.');}));
$('source-wave').addEventListener('click',()=>run('Measuring source PCM…',async signal=>{const a=client.model.assets.get(value('source'));const r=await client.sourceWaveform({source:a.name,start:0,stop:a.frames,bins:256},signal);const peak=drawWaveform($('wave'),r.waveform);$('wave-info').textContent=`Original source ${a.name} · visual scale ±${peak.toFixed(3)}`;message('Source waveform shown in preview panel.');}));
$('analyze').addEventListener('click',()=>run('Analyzing note and voice occupancy…',async signal=>{const r=(await client.analysis(128,signal)).analysis,overall=r.overall;metrics('analysis-info',[['Authored notes',overall.notes],['Compiled voices',overall.voices],['Realized notes',overall.realized_note_count],['Max key concurrency',overall.authored_ticks.maximum_concurrency],['Max voice concurrency',overall.compiled_frames.maximum_concurrency],['Voice frame sum',overall.compiled_frames.summed_units]]);drawOccupancy($('occupancy'),overall);message('Score occupancy measured without rendering audio.');}));
window.addEventListener('pagehide',releaseAudio);controls();
