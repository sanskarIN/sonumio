"""Deterministic symbolic rehearsal clicks on an exact MIDI bar/beat grid.

The click is an additional MIDI percussion track, not a generated audio file
and not a scheduled external device command. Playback instruments can map
the standard percussion pitches differently; no GM sound fidelity is claimed.

Creating a click uses exact rational bar boundaries, explicit tick-rounding,
source SHA-256 verification and full binary replay. It never alters a note
in the source, never imports an external sound or silently joins shared drum
channels without explicit authorization.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from fractions import Fraction
from hashlib import sha256 as _sha256

from .contracts import MidiIntegrityError,MidiLimitError,MidiWorkstationError,integer
from .midi_meter_grid import build_musical_grid,_round_fraction
from .model import MidiEvent,MidiFile,MidiSnapshot,MidiTrack,META_TRACK_NAME
from .smf import encode_smf,parse_smf

PROTOCOL='sonumio-midi-symbolic-rehearsal-click-v1'
MAX_CLICK_NOTES=8192
CLICK_CHANNEL=9


@dataclass(frozen=True,slots=True)
class ClickTrackOptions:
    accent_pitch:int=37
    ordinary_pitch:int=42
    accent_velocity:int=115
    ordinary_velocity:int=82
    gate_ticks:int=24
    rounding:str='nearest'
    allow_existing_percussion:bool=False
    promote_format0:bool=False
    target_track_name:str='Sonumio rehearsal click'
    maximum_notes:int=MAX_CLICK_NOTES

    def __post_init__(self):
        for name in ('accent_pitch','ordinary_pitch'):
            integer(getattr(self,name),name,0,127)
        for name in ('accent_velocity','ordinary_velocity'):
            integer(getattr(self,name),name,1,127)
        integer(self.gate_ticks,'click gate ticks',1,4096)
        integer(self.maximum_notes,'maximum click notes',1,MAX_CLICK_NOTES)
        if self.rounding not in ('exact','nearest','floor','ceil'):
            raise MidiWorkstationError('Unknown click beat rounding policy')
        if type(self.allow_existing_percussion) is not bool or type(self.promote_format0) is not bool:
            raise MidiWorkstationError('Click track permission flags must be bool')
        name=self.target_track_name
        if (type(name) is not str or not 1<=len(name)<=64
                or any(ord(ch)<32 or ord(ch)==127 for ch in name)
                or len(name.encode('utf-8'))>96):
            raise MidiWorkstationError('Rehearsal click name must be short safe UTF-8')


@dataclass(frozen=True,slots=True)
class ClickTrackReceipt:
    source_sha256:str
    output_sha256:str
    original_format:int
    output_format:int
    original_tracks:int
    output_tracks:int
    click_track_index:int
    created_clicks:int
    accents:int
    ordinary_clicks:int
    rounded_positions:int
    clipped_gates:int
    bars:int
    shared_percussion_authorized:bool
    end_tick:int
    output_bytes:int
    protocol:str=PROTOCOL

    def as_dict(self):
        return {**asdict(self),
                'source_channel_events_preserved':True,
                'source_conductor_metadata_preserved':True,
                'external_hardware_output':False,
                'trained_model_inference':False,
                'sound_bank_fidelity_claimed':False,
                'source_file_modified':False}


@dataclass(frozen=True,slots=True)
class ClickTrackResult:
    midi:MidiFile
    encoded:bytes
    receipt:ClickTrackReceipt

    def __post_init__(self):
        if not isinstance(self.midi,MidiFile) or type(self.encoded) is not bytes:
            raise MidiWorkstationError('Invalid rehearsal click result')
        if _sha256(self.encoded).hexdigest()!=self.receipt.output_sha256:
            raise MidiIntegrityError('Rehearsal click output is not source-pinned')


def _click_positions(source:MidiSnapshot,options:ClickTrackOptions):
    grid=build_musical_grid(source,maximum_bars=8192)
    positions=[]
    rounded=0
    for bar in grid.bars:
        beat_length=Fraction(grid.ppqn*4,bar.meter_denominator)
        beat_no=0
        t=bar.start
        while t<bar.stop:
            tick=_round_fraction(t,options.rounding)
            if tick>=source.midi.end:
                raise MidiWorkstationError('Rounded click starts after the source score')
            if tick<Fraction(bar.start):
                raise MidiWorkstationError('Click rounding precedes exact bar start')
            if positions and tick<=positions[-1][0]:
                raise MidiWorkstationError('MIDI tick resolution cannot represent distinct beats')
            positions.append((tick,beat_no==0,bar.stop))
            rounded+=int(t.denominator!=1)
            if len(positions)>options.maximum_notes:
                raise MidiLimitError('Rehearsal click exceeds requested note budget')
            beat_no+=1
            t+=beat_length
    return grid,positions,rounded


def append_click_track(source:MidiSnapshot,
                       options:ClickTrackOptions=ClickTrackOptions())->ClickTrackResult:
    if not isinstance(source,MidiSnapshot) or not isinstance(options,ClickTrackOptions):
        raise MidiWorkstationError('Expected bounded MIDI source and typed click options')
    original=source.midi
    if original.format==2:
        raise MidiWorkstationError('MIDI format 2 contains unrelated sequences; no global click')
    if original.format==0 and not options.promote_format0:
        raise MidiWorkstationError('Format 0 needs explicit conversion to format 1')
    if original.division.smpte:
        raise MidiWorkstationError('SMPTE files need an explicit musical PPQN grid')
    if len(original.tracks)>=64:
        raise MidiLimitError('Click track exceeds MIDI maximum track count')
    occupied=any(e.is_channel and e.channel_number==CLICK_CHANNEL
                 for track in original.tracks for e in track.events)
    if occupied and not options.allow_existing_percussion:
        raise MidiWorkstationError('Existing MIDI percussion requires explicit click-channel sharing')
    grid,beats,rounded=_click_positions(source,options)
    events=[MidiEvent.meta(0,META_TRACK_NAME,options.target_track_name.encode('utf-8'))]
    clipped=0
    for tick,accent,bar_end in beats:
        pitch=options.accent_pitch if accent else options.ordinary_pitch
        velocity=options.accent_velocity if accent else options.ordinary_velocity
        stop=min(source.midi.end,_round_fraction(bar_end,'floor'),tick+options.gate_ticks)
        # On fractional-meter boundaries a floor could equal a just-rounded
        # final click onset. Never synthesize a zero-duration percussion note.
        if stop<=tick:
            raise MidiWorkstationError('Click gate collapses at the musical bar boundary')
        clipped+=int(stop-tick<options.gate_ticks)
        events.append(MidiEvent.channel(tick,0x9,CLICK_CHANNEL,pitch,velocity))
        events.append(MidiEvent.channel(stop,0x8,CLICK_CHANNEL,pitch,0))
    if not beats:
        raise MidiWorkstationError('Musical grid contains no representable clicks')
    # Note-offs precede next onset where the boundary tick is shared.
    events.sort(key=lambda e:(e.tick, 0 if e.is_note_off else 1))
    click=MidiTrack.from_events(tuple(events),end=original.end)
    result=MidiFile(1,original.division,original.tracks+(click,))
    if result.tracks[:-1]!=original.tracks:
        raise MidiIntegrityError('Click renderer rewrote original MIDI events')
    encoded=encode_smf(result)
    if parse_smf(encoded).midi!=result:
        raise MidiIntegrityError('Click track differs after SMF serialization')
    digest=_sha256(encoded).hexdigest()
    receipt=ClickTrackReceipt(source.sha256,digest,original.format,result.format,
        len(original.tracks),len(result.tracks),len(original.tracks),len(beats),
        sum(accent for _,accent,_ in beats),sum(not accent for _,accent,_ in beats),
        rounded,clipped,len(grid.bars),occupied,original.end,len(encoded))
    return ClickTrackResult(result,encoded,receipt)
