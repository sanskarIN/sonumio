import test from 'node:test';
import assert from 'node:assert/strict';
import {Clock,validateSummary,validatePreview} from '../contract.mjs';
import {addNote,updateNote,deleteNotes,newNoteName,viewport,noteRect,locationAt,hitNote,quantizePosition,moveNote,EditHistory} from '../editor.mjs';
import {example} from './fixture.mjs';
test('tempo change exact fractions and inverse',()=>{
    const clock=new Clock({ppq:3,points:[{tick:0,milli_bpm:120000},{tick:2,milli_bpm:90000}]},8000,10);
    assert.equal(clock.frame(1),1333);assert.equal(clock.frame(2),2667);assert.equal(clock.frame(3),4444);
    assert.equal(clock.firstTick(2668),3);assert.equal(clock.firstTick(2667),2);
});
test('clock collisions and future tie rounding',()=>{
    const clock=new Clock({ppq:9600,points:[{tick:0,milli_bpm:400000}]},8000,100);
    assert.equal(clock.frame(4),1);assert.equal(clock.firstTick(1),4);assert.equal(clock.frame(12),2);
});
for(const mutate of [r=>r.project.score.notes[0].key=128,r=>r.project.score.notes[0].part='bad',r=>r.project.bank.programs[0].zones[0].stop=999,r=>r.timeline.body_frames=25,r=>r.project.score.tempo.points[0].tick=1,r=>r.project.score.notes.push({...r.project.score.notes[0]})]){
    test('invalid server summary rejected',()=>{const r=example();mutate(r);assert.throws(()=>validateSummary(r));});
}
test('edit operations preserve unmodified expressive curves',()=>{
    const m=validateSummary(example());const n=m.notes.get('note');
    assert.deepEqual(updateNote(m,'note',{key:72}),{op:'update-note',name:'note',changes:{key:72}});
    assert.deepEqual(addNote(m,{...n,name:newNoteName(m)}).note.name,'note-1');
    assert.throws(()=>addNote(m,n));assert.throws(()=>updateNote(m,'note',{key:200}));
    assert.deepEqual(deleteNotes(m,['note','note']),{op:'remove-notes',names:['note']});
    assert.throws(()=>updateNote(m,'note',{}));
});
test('roll geometry inverse and clipping',()=>{
    const m=validateSummary(example());const v=viewport(m,4,16,48,24);const n=m.notes.get('note');
    const r=noteRect(n,v,1000,480);assert.equal(r.x,52);assert.equal(r.width,237);
    assert.equal(hitNote([n],v,r.x+1,r.y+1,1000,480),n);
    assert.equal(locationAt(v,r.x+1,r.y+1,1000,480).key,60);
    assert.equal(noteRect({...n,stop_tick:4},v,1000,480),null);
    assert.equal(locationAt(v,10,10,1000,480),null);
});
test('note movement clamps start and retains duration',()=>{
    const m=validateSummary(example());assert.equal(quantizePosition(3,2,24),4);
    assert.deepEqual(moveNote(m,'note',23,61,4).changes,{start_tick:16,stop_tick:24,key:61});
});
test('preview options enforce region and selected part',()=>{
    const m=validateSummary(example());assert.deepEqual(validatePreview(m,{start:0,stop:10,part:'main',gain:.5}),{start:0,stop:10,part:'main',gain:.5,bins:256});
    assert.throws(()=>validatePreview(m,{start:10,stop:25,gain:1}));assert.throws(()=>validatePreview(m,{start:0,stop:10,part:'missing',gain:1}));
});
test('history only mutates after successful inverse',async()=>{
    const initial=validateSummary(example()), raw=example();raw.archive_sha256='b'.repeat(64);raw.project.score.notes[0].key=61;
    const updated=validateSummary(raw),history=new EditHistory();history.record(initial,updateNote(initial,'note',{key:61}),updated);
    const client={model:updated,async edit(){throw new Error('conflict');}};
    await assert.rejects(history.undo(client));assert.equal(history.canUndo,true);assert.equal(history.canRedo,false);
    client.edit=async ops=>{assert.equal(ops[0].changes.key,60);client.model=initial;return initial;};
    await history.undo(client);assert.equal(history.canRedo,true);assert.equal(history.canUndo,false);
    client.edit=async ops=>{assert.equal(ops[0].changes.key,61);client.model=updated;return updated;};
    await history.redo(client);assert.equal(history.canUndo,true);assert.equal(history.canRedo,false);
});
