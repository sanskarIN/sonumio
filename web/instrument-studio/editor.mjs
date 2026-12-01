import {assert, integer, noteFields, MAX_NOTES} from './contract.mjs';
const EDITABLE=['part','start_tick','stop_tick','key','velocity','gain','pan','chance_per_mille'];
export function noteDraft(model, fields) {
    const note=Object.fromEntries(['name',...EDITABLE].map(k=>[k,fields[k]]));
    return noteFields(note,model.parts,model.clock.length);
}
export function addNote(model, fields) {
    const note=noteDraft(model,fields);
    assert(!model.notes.has(note.name),'Note identifier already exists');
    assert(model.notes.size<MAX_NOTES,'Maximum note count reached');
    return {op:'add-note',note};
}
export function updateNote(model, name, fields) {
    const old=model.notes.get(name);
    assert(old,'Selected note no longer exists');
    const candidate=noteDraft(model,{...old,...fields,name});
    const changes=Object.fromEntries(EDITABLE.filter(k=>candidate[k]!==old[k]).map(k=>[k,candidate[k]]));
    assert(Object.keys(changes).length>0,'No note fields changed');
    return {op:'update-note',name,changes};
}
export function deleteNotes(model,names) {
    const list=[...new Set(names)];
    assert(list.length>0&&list.length<=MAX_NOTES&&list.every(n=>model.notes.has(n)),'Unknown or empty note selection');
    return {op:'remove-notes',names:list};
}
export function newNoteName(model) {
    for(let i=1;i<=MAX_NOTES+1;i++) if(!model.notes.has(`note-${i}`)) return `note-${i}`;
    throw new Error('No available note identifier');
}
export function filterNotes(model,part) {
    assert(part===''||model.parts.has(part),'Unknown part filter');
    return [...model.notes.values()].filter(n=>!part||n.part===part).sort((a,b)=>a.start_tick-b.start_tick||a.key-b.key||a.name.localeCompare(b.name));
}
export function quantizePosition(tick,grid,length) {
    integer(tick,0,length-1,'tick');integer(grid,1,length,'grid');
    return Math.min(length-1,Math.floor((2*tick+grid)/(2*grid))*grid);
}
export function moveNote(model,name,tick,key,grid=1) {
    const old=model.notes.get(name);assert(old,'Unknown note');
    const duration=old.stop_tick-old.start_tick;
    const start=Math.min(model.clock.length-duration,quantizePosition(tick,grid,model.clock.length));
    return updateNote(model,name,{start_tick:start,stop_tick:start+duration,key});
}
export function viewport(model, start, span, lowKey, rows) {
    const length=model.clock.length;
    integer(span,1,length,'visible tick span');
    integer(start,0,length-span,'view start');
    integer(rows,1,128,'visible pitch rows');
    integer(lowKey,0,128-rows,'lowest visible key');
    return {start,stop:start+span,span,lowKey,highKey:lowKey+rows-1,rows};
}
export function noteRect(note, view, width, height, gutter=52, top=24) {
    if(note.stop_tick<=view.start||note.start_tick>=view.stop||note.key<view.lowKey||note.key>view.highKey) return null;
    const x=t=>gutter+(t-view.start)*(width-gutter)/view.span;
    const left=x(Math.max(note.start_tick,view.start));
    const right=x(Math.min(note.stop_tick,view.stop));
    const row=(height-top)/view.rows;
    return {x:left,y:top+(view.highKey-note.key)*row+1,width:Math.max(1,right-left),height:Math.max(1,row-2)};
}
export function locationAt(view,x,y,width,height,gutter=52,top=24) {
    if(x<gutter||x>=width||y<top||y>=height)return null;
    return {tick:view.start+Math.floor((x-gutter)*view.span/(width-gutter)),key:view.highKey-Math.floor((y-top)*view.rows/(height-top))};
}
export function hitNote(notes,view,x,y,width,height) {
    for(const note of [...notes].reverse()) {
        const r=noteRect(note,view,width,height);
        if(r&&x>=r.x&&x<r.x+r.width&&y>=r.y&&y<r.y+r.height)return note;
    }
    return null;
}
export function keyName(key) {
    integer(key,0,127,'MIDI key');
    return `${['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'][key%12]}${Math.floor(key/12)-1}`;
}
// Undo/redo contains only explicit reversible edit operations, never a
// resubmitted project document (whose uint64 seed may be inexact in JS).
export class EditHistory {
    constructor(limit=50) {this.limit=integer(limit,1,100,'history limit');this.undoStack=[];this.redoStack=[];}
    clear(){this.undoStack=[];this.redoStack=[];}
    get canUndo(){return this.undoStack.length>0;}
    get canRedo(){return this.redoStack.length>0;}
    record(model,operation,updated){
        if(model.summary.archive_sha256===updated.summary.archive_sha256)return;
        let inverse;
        if(operation.op==='add-note')inverse=[{op:'remove-notes',names:[operation.note.name]}];
        else if(operation.op==='update-note'){
            const old=model.notes.get(operation.name);assert(old,'Missing prior note');
            inverse=[{op:'update-note',name:operation.name,changes:Object.fromEntries(Object.keys(operation.changes).map(k=>[k,old[k]]))}];
        }else if(operation.op==='remove-notes')inverse=operation.names.map(name=>({op:'add-note',note:model.notes.get(name)}));
        else throw new Error('Operation not supported by local history');
        this.undoStack.push({forward:[operation],inverse,expected:updated.summary.archive_sha256});
        if(this.undoStack.length>this.limit)this.undoStack.shift();
        this.redoStack=[];
    }
    async undo(client,signal){
        assert(this.canUndo,'No undo history');const entry=this.undoStack.at(-1);
        assert(client.model.summary.archive_sha256===entry.expected,'Project changed; refresh clears local history');
        const updated=await client.edit(entry.inverse,signal);
        this.undoStack.pop();this.redoStack.push({...entry,expected:updated.summary.archive_sha256});
        if(this.canUndo)this.undoStack.at(-1).expected=updated.summary.archive_sha256;
        return updated;
    }
    async redo(client,signal){
        assert(this.canRedo,'No redo history');const entry=this.redoStack.at(-1);
        assert(client.model.summary.archive_sha256===entry.expected,'Project changed; refresh clears local history');
        const updated=await client.edit(entry.forward,signal);
        this.redoStack.pop();this.undoStack.push({...entry,expected:updated.summary.archive_sha256});
        if(this.canRedo)this.redoStack.at(-1).expected=updated.summary.archive_sha256;
        return updated;
    }
}
