"""Synthetic SF2 bytes only; no external or licensed sample assets."""
from dataclasses import replace
from hashlib import sha256
import struct
import numpy as np
import pytest
from sonumio.audio_core.sample_instrument_sf2 import parse_soundfont
from sonumio.audio_core.sample_instrument_sf2_import import (SoundFontImportPlan,PresetBinding,import_soundfont,parse_soundfont_import,ALWAYS_APPROXIMATIONS)
from sonumio.audio_core.errors import AudioContractError,AudioFormatError,AudioIntegrityError,AudioLimitError
from sonumio.audio_core.sample_sequence import SequenceError


def chunk(name,data):return name+struct.pack('<I',len(data))+data+(b'\0' if len(data)&1 else b'')
def group(name,data):return chunk(b'LIST',name+b''.join(data))
def pack(fmt,rows):return b''.join(struct.pack(fmt,*row) for row in rows)
def ranges(low,high):return low|(high<<8)


def sf2(*,preset_global=(),preset_local=(),inst_global=(),inst_local=(),kind=1,rate=8000,extension=False,custom=False,bad_sample=False,bad_reference=False):
    samples=np.arange(-64,64,dtype='<i2')*256
    ph=[(b'Preset',3,2,0,0,0,0),(b'EOP',0,0,1+bool(preset_global),0,0,0)]
    ih=[(b'Instrument',0),(b'EOI',1+bool(inst_global))]
    def bags(global_,local_,ref):
        groups=([global_] if global_ else [])+[(*local_,ref)]
        generators=[];indices=[];mods=[]
        for j,g in enumerate(groups):
            indices.append((len(generators),len(mods)))
            generators.extend((a,b&65535) for a,b in g)
            if custom and j==0:mods.append((2,48,10,0,0))
        indices.append((len(generators),len(mods)));generators.append((0,0));mods.append((0,0,0,0,0))
        return indices,generators,mods
    pb,pg,pm=bags(preset_global,preset_local,(41,99 if bad_reference else 0))
    ib,ig,im=bags(inst_global,inst_local,(53,0))
    sh=[(b'Sample',0,200 if bad_sample else 128,16,96,rate,60,5,0,kind),(b'EOS',0,0,0,0,0,0,0,0,0)]
    info=group(b'INFO',[chunk(b'ifil',struct.pack('<HH',2,4)),chunk(b'INAM',b'Synthetic\0')])
    sdta=group(b'sdta',[chunk(b'smpl',samples.tobytes())]+([chunk(b'sm24',b'\x01'*128)] if extension else []))
    pdta=group(b'pdta',[chunk(n,pack(f,r)) for n,f,r in [(b'phdr','<20sHHHIII',ph),(b'pbag','<HH',pb),(b'pmod','<HHhHH',pm),(b'pgen','<HH',pg),(b'inst','<20sH',ih),(b'ibag','<HH',ib),(b'imod','<HHhHH',im),(b'igen','<HH',ig),(b'shdr','<20sIIIIIBbHH',sh)]])
    return chunk(b'RIFF',b'sfbk'+info+sdta+pdta),samples


def plan(raw,extra=()):return SoundFontImportPlan(sha256(raw).hexdigest(),(PresetBinding(2,3,'imported'),),output_rate=8000,accepted_losses=(*ALWAYS_APPROXIMATIONS,*extra))


def test_inspection_and_exact_pcm_conversion():
    raw,x=sf2();f=parse_soundfont(raw)
    assert f.version==(2,4) and f.presets[0].name=='Preset' and f.samples[0].frames==128
    p=plan(raw);assert parse_soundfont_import(p.encode())==p
    result=import_soundfont(raw,p);z=result.selection.bank.programs[0].zones[0]
    assert z.root_note==60 and z.tuning_cents==5 and z.loop is None
    np.testing.assert_array_equal(result.selection.sources[z.source].samples[0],x.astype(np.float32)/32768.)
    assert not result.summary()['soundfont_playback_equivalent']


def test_global_local_overlay_and_preset_intersection():
    raw,_=sf2(preset_global=((43,ranges(40,100)),(51,1),(17,100)),preset_local=((43,ranges(48,76)),(52,-20)),
              inst_global=((43,ranges(20,90)),(44,ranges(10,80)),(17,-50),(48,20)),
              inst_local=((43,ranges(60,80)),(44,ranges(40,100)),(58,62),(54,1),(57,4),(0,2),(1,-2)))
    r=import_soundfont(raw,plan(raw));z=r.rows[0].zone
    assert (z.key_low,z.key_high,z.velocity_low,z.velocity_high)==(60,76,40,100)
    assert z.root_note==62 and z.tuning_cents==85 and z.pan==.1
    assert z.gain==pytest.approx(10**(-20/200))
    assert (z.loop.start,z.loop.stop)==(14,94) and z.choke_group=='exclusive-4'
    assert (r.rows[0].source_start,r.rows[0].source_stop)==(2,126)


@pytest.mark.parametrize('extra,kwargs,loss',[ ((),{'inst_local':((54,3),)},'release-loop-exits-at-boundary'),
    ((),{'extension':True},'24bit-low-byte-omitted'),((),{'inst_local':((56,50),)},'nonstandard-scale-tuning-omitted'),
    ((),{'inst_local':((8,9000),)},'instrument-generator-8-omitted'),((),{'custom':True},'custom-modulators-omitted') ])
def test_explicit_losses_required(extra,kwargs,loss):
    raw,_=sf2(**kwargs)
    with pytest.raises(SequenceError,match=loss):import_soundfont(raw,plan(raw,extra))


def test_explicit_release_loop_and_24bit_loss():
    raw,_=sf2(inst_local=((54,3),),extension=True)
    r=import_soundfont(raw,plan(raw,('release-loop-exits-at-boundary','24bit-low-byte-omitted')))
    assert r.rows[0].zone.loop is not None and '24bit-low-byte-omitted' in r.losses


@pytest.mark.parametrize('kwargs',[{'bad_sample':True},{'bad_reference':True},{'inst_local':((17,2),(17,3))},{'inst_local':((43,ranges(80,20)),)}])
def test_malformed_sf2_rejected(kwargs):
    raw,_=sf2(**kwargs)
    with pytest.raises(AudioFormatError):parse_soundfont(raw)


@pytest.mark.parametrize('kwargs',[{'kind':2},{'rate':4000},{'inst_local':((0,-1),)},{'inst_local':((54,2),)},{'inst_local':((58,255),)}])
def test_unsupported_selected_zone_rejected(kwargs):
    raw,_=sf2(**kwargs)
    with pytest.raises((SequenceError,AudioContractError)):import_soundfont(raw,plan(raw))


def test_malformed_container_and_wrong_hash():
    raw,_=sf2()
    for data in [raw+b'x',raw[:-1],b'RIFX'+raw[4:]]:
        with pytest.raises((AudioFormatError,AudioLimitError)):parse_soundfont(data)
    with pytest.raises(AudioIntegrityError):import_soundfont(raw,replace(plan(raw),source_sha256='0'*64))
