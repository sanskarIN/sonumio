from hashlib import sha256
import json

import pytest

from sonumio.audio_core.sample_musical_grid import encode_grid_score
from sonumio.audio_core.sample_metronome import MetronomeOptions, encode_metronome_options
from sonumio.audio_core.sample_preview_io import encode_preview_options
from sonumio.audio_core.sample_project_cli import main
from sonumio.audio_core.sample_sequence_preview import FrameRegion, PreviewOptions
from sonumio.audio_core.sample_transport_script import TransportScript, TransportOperation, encode_transport_script
from sonumio.audio_core.waveio import inspect_wav_bytes
from test_audio_core_sample_musical_grid import score_fixture
from test_audio_core_sample_preview_transport import setup


def files(tmp_path):
    _, options, bundle = setup()
    from sonumio.audio_core.sample_sequence_bundle import create_bundle
    paths = [tmp_path / name for name in ('bundle.zip','options.json','script.json')]
    paths[0].write_bytes(create_bundle(bundle.project,bundle.sources))
    paths[1].write_bytes(encode_preview_options(options))
    script=TransportScript(bundle.archive_sha256,(TransportOperation('play'),TransportOperation('pull',frames=100)))
    paths[2].write_bytes(encode_transport_script(script))
    return [str(p) for p in paths]


@pytest.mark.parametrize('bits',[8,16,24,32])
def test_transport_cli_exports_exact_checked_wav(tmp_path,capsys,bits):
    args=['transport',*files(tmp_path)]
    output=tmp_path/'out.wav'
    assert main(args)==0
    report=json.loads(capsys.readouterr().out)
    assert report['frames_emitted']==100
    assert 'wav' not in report
    args += ['--output',str(output),'--bits',str(bits),'--dither-seed','5']
    assert main(args+['--expected-output-sha256','0'*64])==2
    assert not output.exists()
    capsys.readouterr()
    assert main(args)==0
    report=json.loads(capsys.readouterr().out)
    data=output.read_bytes()
    assert report['wav']['wav_sha256']==sha256(data).hexdigest()
    info,_=inspect_wav_bytes(data)
    assert (info.frames,info.sample_rate,info.channels,info.bits_per_sample)==(100,8000,1,bits)
    assert main(args)==2
    assert output.read_bytes()==data
    capsys.readouterr()
    assert main(args+['--overwrite','--expected-output-sha256',sha256(data).hexdigest()])==0
    assert output.read_bytes()==data


def test_transport_alias_and_empty_audio_protection(tmp_path,capsys):
    args=['transport',*files(tmp_path)]
    assert main(args+['--output',args[1],'--overwrite'])==2
    assert main(args+['--bits','16'])==2
    script_path=tmp_path/'script.json'
    from sonumio.audio_core.sample_transport_script import parse_transport_script
    original=parse_transport_script(script_path.read_bytes())
    script_path.write_bytes(encode_transport_script(TransportScript(original.bundle_sha256,(TransportOperation('pause'),))))
    output=tmp_path/'out.wav'
    assert main(args+['--output',str(output)])==2
    assert not output.exists()
    assert main(args)==0
    assert json.loads(capsys.readouterr().out)['frames_emitted']==0


def test_metronome_cli_schedule_region_and_export(tmp_path,capsys):
    score=tmp_path/'score.json';score.write_bytes(encode_grid_score(score_fixture()))
    options=tmp_path/'click.json';options.write_bytes(encode_metronome_options(MetronomeOptions(3,channels=2)))
    args=['metronome',str(score),'--options',str(options),'--sample-rate','8000']
    assert main(args+['--schedule-only','--events'])==0
    report=json.loads(capsys.readouterr().out)
    assert report['click_count']==60 and len(report['events'])==60
    assert 'render' not in report
    output=tmp_path/'click.wav'
    assert main(args+['--schedule-only','--output',str(output)])==2
    assert main(args+['--schedule-only','--region','0','100'])==2
    assert not output.exists()
    capsys.readouterr()
    assert main(args+['--region','31990','32300','--output',str(output)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['render']['region']=={'start':31990,'stop':32300}
    assert report['wav']['frames']==310
    info,_=inspect_wav_bytes(output.read_bytes())
    assert (info.frames,info.channels)==(310,2)
