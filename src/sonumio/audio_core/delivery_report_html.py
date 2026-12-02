"""Bounded, CSP-hardened, dependency-free static views of Sonumio audio QA JSON.

This renderer NEVER verifies original WAV bytes. It authenticates a supplied
report JSON with a trusted SHA256 and validates its schema. That report's
claimed WAV verification is displayed as *reported provenance*, never as a
new cryptographic statement by this visualization layer.

No network, JavaScript, remote font or audio source is embedded. Every field
containing untrusted text is HTML escaped; numeric charts use validated
finite numbers only. The HTML can be saved and opened locally or printed.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import html
import json
import math
import re

MAX_JSON_BYTES=2*1024*1024
MAX_FINDINGS=4096
MAX_PANELS=128
MAX_NAME=160
_SHA=re.compile(r"[0-9a-f]{64}\Z")

AUDIT="sonumio-verified-audio-delivery-report-v1"
COMPARE="sonumio-verified-delivery-comparison-v1"
ALIGNMENT="sonumio-sha-verified-release-waveform-alignment-v1"
BATCH_COMPARE="sonumio-verified-release-comparison-batch-report-v1"
BATCH_AUDIT="sonumio-verified-delivery-batch-report-v1"
STEREO="sonumio-verified-stereo-numerical-delivery-v1"
STEREO_BATCH="sonumio-stereo-verified-batch-report-v1"
STEREO_COMPARE="sonumio-stereo-release-comparison-v1"
STEREO_COMPARE_BATCH="sonumio-stereo-release-comparison-batch-report-v1"
REPORT_TYPES={
    AUDIT:"Single WAV delivery audit",
    COMPARE:"Release-to-release numeric comparison",
    ALIGNMENT:"Measured waveform alignment",
    BATCH_COMPARE:"Release comparison batch",
    BATCH_AUDIT:"Verified WAV audit batch",
    STEREO:"Verified stereo delivery diagnostics",
    STEREO_BATCH:"Verified stereo delivery batch",
    STEREO_COMPARE:"Stereo release numerical comparison",
    STEREO_COMPARE_BATCH:"Stereo release comparison batch",
}


class ReportHtmlError(ValueError):
    """Malformed, unpinned, or unsupported report visualization request."""


def _unique_pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ReportHtmlError("Duplicate field in QA report JSON")
        result[key]=value
    return result


def _reject_constant(value):
    raise ReportHtmlError("Nonfinite report JSON number")


def _is_number(value):
    return type(value) in (float,int) and math.isfinite(value)


def _number(value, *, low=-1e9, high=1e9, allow_none=True):
    if value is None and allow_none:return None
    if not _is_number(value) or not low<=value<=high:
        raise ReportHtmlError("Expected bounded finite numeric report metric")
    return float(value)


def _text(value, *, limit=MAX_NAME):
    if type(value) is not str or len(value)>limit:
        raise ReportHtmlError("Expected bounded report label")
    if any(ord(ch)<32 for ch in value):
        raise ReportHtmlError("Control character in report label")
    return value


def _hash(value):
    if type(value) is not str or not _SHA.fullmatch(value):
        raise ReportHtmlError("Expected strict lowercase SHA256 in report")
    return value


def _escaped(value):
    return html.escape(str(value),quote=True)


def _format_number(value, unit="",digits=3):
    n=_number(value)
    if n is None:return "not measured"
    if abs(n)<.0000005 and n!=0:
        label=f"{n:.3e}"
    else:
        label=f"{n:,.{digits}f}".rstrip('0').rstrip('.')
    return label+(" "+unit if unit else "")


def _field(obj,key,*,optional=False):
    if type(obj) is not dict or (key not in obj and not optional):
        raise ReportHtmlError("Missing required QA report field: "+key)
    return obj.get(key)


def _rows(value,*,limit=MAX_FINDINGS):
    if type(value) is not list or len(value)>limit:
        raise ReportHtmlError("Invalid bounded QA table")
    return value


def _metric(obj,key,unit="",*,optional=False):
    value=_field(obj,key,optional=optional)
    return _format_number(value,unit)


@dataclass(frozen=True,slots=True)
class ReportPanel:
    title: str
    rows: tuple[tuple[str,str],...]

    def __post_init__(self):
        _text(self.title)
        if len(self.rows)>64:
            raise ReportHtmlError("Too many metrics in panel")
        for key,value in self.rows:
            _text(key)
            _text(value,limit=320)


@dataclass(frozen=True,slots=True)
class ReportTable:
    title: str
    columns: tuple[str,...]
    rows: tuple[tuple[str,...],...]

    def __post_init__(self):
        _text(self.title)
        if not 1<=len(self.columns)<=8 or len(self.rows)>MAX_FINDINGS:
            raise ReportHtmlError("Invalid report table dimensions")
        for label in self.columns:
            _text(label)
        for item in self.rows:
            if len(item)!=len(self.columns):
                raise ReportHtmlError("Report table has inconsistent row width")
            for cell in item:
                _text(cell,limit=320)


@dataclass(frozen=True,slots=True)
class NormalizedHtmlReport:
    title: str
    subtitle: str
    passed: bool
    source_hashes: tuple[tuple[str,str],...]
    panels: tuple[ReportPanel,...]
    tables: tuple[ReportTable,...]
    provenance_note: str


def _finding_table(findings):
    data=[]
    for record in _rows(findings):
        code=_text(_field(record,'code'))
        value=_number(_field(record,'measured'),allow_none=True)
        limit=_number(_field(record,'limit'),allow_none=False)
        unit=_text(_field(record,'unit',optional=True) or '')
        data.append((code,_format_number(value,unit),_format_number(limit,unit)))
    return ReportTable("Numerical findings",("Check","Measured","Limit"),tuple(data))


def _approval(document,*,key='passed'):
    val=_field(document,key)
    if type(val) is not bool:
        raise ReportHtmlError("QA pass status must be Boolean")
    return val


def _audit_normalize(doc):
    if _field(doc,'source_verified') is not True:
        raise ReportHtmlError("QA source verification was not reported")
    quality=_field(doc,'quality')
    loud=_field(doc,'integrated_loudness')
    h=_hash(_field(doc,'source_sha256'))
    metrics=ReportPanel("Source & signal",
        (("Sample rate",_metric(doc,"sample_rate","Hz")),
         ("Channels",_metric(doc,"channels")),
         ("Duration",_metric(doc,"frames","frames")),
         ("Sample peak",_metric(quality,"peak_amplitude","linear")),
         ("RMS",_metric(quality,"rms_amplitude","linear")),
         ("DC offset",_metric(quality,"dc_offset_absolute","linear")),
         ("Clipping fraction",_metric(quality,"clipping_fraction"))))
    loudrows=[("Integrated loudness",_metric(loud,"integrated_lkfs","LKFS")),
              ("Highest momentary",_metric(loud,"maximum_momentary_lkfs","LKFS"))]
    if doc.get("loudness_range") is not None:
        loudrows.append(("Loudness range",_metric(doc["loudness_range"],"range_lu","LU")))
    if doc.get("finite_sinc_peak") is not None:
        loudrows.append(("Finite-sinc peak estimate",_metric(doc["finite_sinc_peak"],"estimated_peak","linear")))
    return NormalizedHtmlReport(REPORT_TYPES[AUDIT],"Single-source numerical audit",_approval(doc),
        (("Source WAV SHA256",h),), (metrics,ReportPanel("Loudness and peak",tuple(loudrows))),
        (_finding_table(_field(doc,"findings")),),
        "The underlying Sonumio audit reports full WAV verification; this HTML conversion only verifies the pinned JSON report, not the WAV again.")


def _compare_normalize(doc):
    if _field(doc,"both_sources_verified") is not True:
        raise ReportHtmlError("Both release sources must be reported verified")
    hashes=(("Baseline WAV SHA256",_hash(_field(doc,"baseline_sha256"))),
            ("Candidate WAV SHA256",_hash(_field(doc,"candidate_sha256"))))
    records=[]
    for row in _rows(_field(doc,"deltas"),limit=128):
        if type(row) is not dict:raise ReportHtmlError("Invalid delta table record")
        unit=_text(_field(row,"unit"))
        records.append((_text(_field(row,"code")),
            _metric(row,"baseline",unit),_metric(row,"candidate",unit),
            _metric(row,"signed_change",unit)))
    table=ReportTable("Measured changes",("Metric","Baseline","Candidate","Change"),tuple(records))
    return NormalizedHtmlReport(REPORT_TYPES[COMPARE],"Two pinned PCM releases",_approval(doc),hashes,
        (ReportPanel("Provenance",(("Baseline audit",_hash(_field(doc,"baseline_audit_sha256"))),
          ("Candidate audit",_hash(_field(doc,"candidate_audit_sha256"))),
          ("Comparison policy",_hash(_field(doc,"policy_sha256"))))),),
        (table,_finding_table(_field(doc,"findings"))),
        "Both sources were reported verified by Sonumio. This viewer checks only the supplied report JSON digest and does not re-open either WAV.")


def _alignment_normalize(doc):
    if _field(doc,"both_sources_verified") is not True:
        raise ReportHtmlError("Sources not reported verified")
    hashes=(("Baseline WAV SHA256",_hash(_field(doc,"baseline_sha256"))),
            ("Candidate WAV SHA256",_hash(_field(doc,"candidate_sha256"))))
    records=[]
    for row in _rows(_field(doc,"windows"),limit=3):
        value=_field(row,"usable")
        if type(value) is not bool:raise ReportHtmlError("Alignment usability must be Boolean")
        records.append((_metric(row,"start_frame","frames"),
            _metric(row,"stop_frame","frames"),
            _metric(row,"signed_lag_frames","frames"),
            _metric(row,"signed_correlation"),
            _metric(row,"amplitude_ratio"),
            "Measured" if value else "Insufficient signal"))
    return NormalizedHtmlReport(REPORT_TYPES[ALIGNMENT],"Timing, gain and polarity",_approval(doc),hashes,
        (ReportPanel("Measured alignment",(("Sample rate",_metric(doc,"sample_rate","Hz")),
            ("Channels",_metric(doc,"channels")),
            ("Frame count",_metric(doc,"frames","frames")),
            ("Usable windows",_metric(doc,"usable_windows")),
            ("Lag variation",_metric(doc,"lag_range_frames","frames")))),),
        (ReportTable("Reference windows",("From","To","Signed lag","Correlation","Gain","Status"),tuple(records)),
         _finding_table(_field(doc,"findings"))),
        "Alignment compares finite samples and can be ambiguous for periodic signals. Verification is asserted by the input report, not repeated in HTML conversion.")


def _batch_normalize(doc,*,comparison):
    if _field(doc,"all_sources_verified" if comparison else "verified_sources") is not True:
        raise ReportHtmlError("Batch input does not report all sources verified")
    reported=_rows(_field(doc,"pairs" if comparison else "items"),limit=8)
    if len(reported)!=_number(_field(doc,"pair_count" if comparison else "file_count"),low=0,high=8,allow_none=False):
        raise ReportHtmlError("Batch count and record table disagree")
    records=[]
    for element in reported:
        label=_text(_field(element,"label"))
        obj=_field(element,"comparison" if comparison else "audit")
        passed=_approval(obj)
        if comparison:
            _hash(_field(obj,"baseline_sha256"));_hash(_field(obj,"candidate_sha256"))
            delta_count=len(_rows(_field(obj,"deltas"),limit=128))
            records.append((label,"Passed" if passed else "Findings",str(delta_count),str(len(_rows(_field(obj,"findings"))))))
        else:
            _hash(_field(obj,"source_sha256"))
            records.append((label,"Passed" if passed else "Findings","—",str(len(_rows(_field(obj,"findings"))))))
    return NormalizedHtmlReport(REPORT_TYPES[BATCH_COMPARE if comparison else BATCH_AUDIT],
        "Authenticated source inventory",_approval(doc),
        (("Manifest SHA256",_hash(_field(doc,"manifest_sha256"))),),
        (ReportPanel("Batch coverage",(("Items",str(len(records))),
                ("Failed policy items",str(sum(row[1]!="Passed" for row in records))))),),
        (ReportTable("Source findings",("Label","Result","Delta metrics","Findings"),tuple(records)),),
        "The batch audit reports verification for each WAV, but this HTML view is a transformation of a pinned JSON report only.")


def _stereo_normalize(doc):
    if _field(doc,"source_verified") is not True:
        raise ReportHtmlError("Stereo source not reported verified")
    h=_hash(_field(doc,"source_sha256"))
    numbers=_field(doc,"numerical")
    panel=ReportPanel("Stereo numerical measurements",(
        ("Sample rate",_metric(doc,"sample_rate","Hz")),
        ("Channels",_metric(doc,"channels")),
        ("Frames",_metric(doc,"frames","frames")),
        ("Centered correlation",_metric(numbers,"centered_correlation")),
        ("Equal-mix RMS retention",_metric(numbers,"equal_mix_retention","fraction")),
        ("RMS imbalance",_metric(numbers,"channel_imbalance_db","dB")),
        ("DC difference",_metric(numbers,"channel_dc_difference","linear")),
        ("Quietest channel RMS",_metric(numbers,"minimum_channel_rms","linear")),
    ))
    return NormalizedHtmlReport(REPORT_TYPES[STEREO],"Left/right fold-down reference",
       _approval(doc),(("Source WAV SHA256",h),),
       (panel,ReportPanel("Numerical policy",(("Policy SHA256",
           _hash(_field(doc,"policy_sha256"))),))),
       (_finding_table(_field(doc,"findings")),),
       "Stereo correlation and equal-weight mono retention are numerical references, not physical phase or listening-quality certification. This viewer only authenticates pinned JSON.")


def _stereo_batch_normalize(doc):
    if _field(doc,"all_sources_verified") is not True:
        raise ReportHtmlError("Stereo batch sources not reported verified")
    raw=_rows(_field(doc,"sources"),limit=8)
    count=_number(_field(doc,"source_count"),low=0,high=8,allow_none=False)
    if len(raw)!=count:
        raise ReportHtmlError("Stereo batch source count mismatch")
    records=[]
    for entry in raw:
        label=_text(_field(entry,"label"))
        metric=_field(entry,"stereo")
        if _field(metric,"protocol")!=STEREO or _field(metric,"source_verified") is not True:
            raise ReportHtmlError("Nested stereo source not reported verified")
        _hash(_field(metric,"source_sha256"))
        status=_approval(metric)
        numeric=_field(metric,"numerical")
        records.append((label,"Passed" if status else "Findings",
            _metric(numeric,"centered_correlation"),
            _metric(numeric,"equal_mix_retention"),
            str(len(_rows(_field(metric,"findings"))))))
    return NormalizedHtmlReport(REPORT_TYPES[STEREO_BATCH],"Pinned stereo source inventory",
       _approval(doc),(("Manifest SHA256",_hash(_field(doc,"manifest_sha256"))),),
       (ReportPanel("Batch coverage",(("Files",str(len(raw))),
           ("Policy SHA256",_hash(_field(doc,"policy_sha256"))))),),
       (ReportTable("Per-source stereo diagnostics",
           ("Label","Status","Correlation","Mono retention","Findings"),tuple(records)),),
       "All source WAVs are reported verified by Sonumio. The HTML viewer independently checks only the trusted JSON report hash.")


def _stereo_comparison_normalize(doc):
    """Render only reports claiming both WAVE inputs were authenticated.

    The viewer checks the SHA-pinned *report* and labels WAV hash values as
    reported provenance. It does not separately authenticate audio sources.
    """
    if (_field(doc,"both_sources_verified") is not True or
            doc.get("source_verified", True) is not True):
        raise ReportHtmlError("Both stereo comparison sources must be reported verified")
    ref_hash=_hash(_field(doc,"reference_sha256"))
    cand_hash=_hash(_field(doc,"candidate_sha256"))
    base=_field(doc,"reference")
    cand=_field(doc,"candidate")
    metrics=_field(doc,"metrics")
    policy_hash=_hash(_field(doc,"policy_sha256"))
    flip=_field(metrics,"strong_correlation_sign_flip")
    if flip is not None and type(flip) is not bool:
        raise ReportHtmlError("Invalid strong-correlation flip status")
    result_panels=(
        ReportPanel("Source geometry",(
            ("Sample rate",_metric(doc,"sample_rate","Hz")),
            ("Channels",_metric(doc,"channels")),
            ("Reference frames",_metric(doc,"reference_frames","frames")),
            ("Candidate frames",_metric(doc,"candidate_frames","frames")),
            ("Frame difference",_metric(metrics,"frame_difference","frames")),
        )),
        ReportPanel("Change relative to reference",(
            ("Centered correlation change",_metric(metrics,"correlation_change")),
            ("Correlation drop",_metric(metrics,"correlation_drop")),
            ("Mono fold-down retention drop",_metric(metrics,"mono_retention_drop","fraction")),
            ("RMS imbalance increase",_metric(metrics,"channel_imbalance_increase_db","dB")),
            ("Inter-channel DC difference increase",_metric(metrics,"channel_dc_difference_increase","linear")),
            ("Minimum channel RMS drop",_metric(metrics,"minimum_channel_rms_drop_db","dB")),
            ("Left/right balance shift",_metric(metrics,"lr_balance_shift_db","dB")),
            ("Strong correlation sign flip",(
                "undefined" if flip is None else "yes" if flip else "no")),
        )),
        ReportPanel("Policy",(("Comparison policy SHA256",policy_hash),)),
    )
    comparative=ReportTable("Reference and candidate stereo levels",
        ("Metric","Reference","Candidate"),(
            ("Centered correlation",_metric(base,"centered_correlation"),
             _metric(cand,"centered_correlation")),
            ("Equal-weight mono retention",_metric(base,"equal_mix_retention"),
             _metric(cand,"equal_mix_retention")),
            ("Left channel RMS",_metric(base,"left_rms","linear"),
             _metric(cand,"left_rms","linear")),
            ("Right channel RMS",_metric(base,"right_rms","linear"),
             _metric(cand,"right_rms","linear")),
        ))
    if _number(_field(doc,"channels"),low=2,high=2,allow_none=False)!=2:
        raise ReportHtmlError("Stereo comparison claims unexpected channel layout")
    return NormalizedHtmlReport(REPORT_TYPES[STEREO_COMPARE],
        "Signed changes in verified stereo delivery statistics",_approval(doc),
        (("Reference WAV SHA256",ref_hash),("Candidate WAV SHA256",cand_hash)),
        result_panels,(comparative,_finding_table(_field(doc,"findings"))),
        "This view authenticates only the supplied SHA256-pinned JSON. It presents Sonumio's reported WAV verification, not a new source verification. Stereo correlation is not physical phase or perceptual quality measurement.")


def _stereo_comparison_batch_normalize(doc):
    if _field(doc,"all_sources_verified") is not True:
        raise ReportHtmlError("Stereo release comparison batch not fully verified")
    count=_number(_field(doc,"pair_count"),low=1,high=8,allow_none=False)
    entries=_rows(_field(doc,"pairs"),limit=8)
    if len(entries)!=count:
        raise ReportHtmlError("Stereo release comparison batch count mismatch")
    manifest_hash=_hash(_field(doc,"manifest_sha256"))
    policy_hash=_hash(_field(doc,"policy_sha256"))
    records=[]
    for entry in entries:
        label=_text(_field(entry,"label"))
        result=_field(entry,"comparison")
        if _field(result,"protocol")!=STEREO_COMPARE or \
           _field(result,"both_sources_verified") is not True or \
           result.get("source_verified", True) is not True:
            raise ReportHtmlError("Nested stereo release comparison lacks source evidence")
        _hash(_field(result,"reference_sha256"))
        _hash(_field(result,"candidate_sha256"))
        metrics=_field(result,"metrics")
        status=_approval(result)
        entry_status=_field(entry,"passed",optional=True)
        if entry_status is not None and (type(entry_status) is not bool or entry_status != status):
            raise ReportHtmlError("Nested stereo comparison pass flag mismatch")
        records.append((label,"Passed" if status else "Findings",
            _metric(metrics,"correlation_drop"),
            _metric(metrics,"mono_retention_drop"),
            _metric(metrics,"lr_balance_shift_db","dB"),
            str(len(_rows(_field(result,"findings"))))))
    return NormalizedHtmlReport(REPORT_TYPES[STEREO_COMPARE_BATCH],
        "All-or-nothing SHA-pinned stereo release comparisons",_approval(doc),
        (("Manifest SHA256",manifest_hash),),
        (ReportPanel("Batch coverage",(("Verified pairs",str(len(records))),
             ("Policy SHA256",policy_hash))),),
        (ReportTable("Stereo regressions by release pair",
            ("Label","Status","Correlation drop","Mono retention drop","LR shift","Findings"),
            tuple(records)),),
        "The batch reports that every WAV source was verified before producing this receipt. This HTML conversion authenticates only the JSON bytes, not the original WAV files.")


def parse_pinned_report_json(raw:bytes,*,expected_sha256:str):
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_JSON_BYTES:
        raise ReportHtmlError("Report JSON must be nonempty and <=2 MiB")
    _hash(expected_sha256)
    if sha256(raw).hexdigest()!=expected_sha256:
        raise ReportHtmlError("Report content changed or SHA256 pin mismatch")
    try:
        doc=json.loads(raw.decode("utf-8"),object_pairs_hook=_unique_pairs,
                       parse_constant=_reject_constant)
    except ReportHtmlError:
        raise
    except (UnicodeError,ValueError,RecursionError) as exc:
        raise ReportHtmlError("Malformed report JSON") from exc
    if type(doc) is not dict or type(doc.get("protocol")) is not str:
        raise ReportHtmlError("Expected a versioned report object")
    return doc


def normalize_report(doc):
    if type(doc) is not dict:
        raise ReportHtmlError("Expected report mapping")
    protocol=_field(doc,"protocol")
    if protocol not in REPORT_TYPES:
        raise ReportHtmlError("Unsupported report protocol")
    if protocol==AUDIT:return _audit_normalize(doc)
    if protocol==COMPARE:return _compare_normalize(doc)
    if protocol==ALIGNMENT:return _alignment_normalize(doc)
    if protocol==STEREO:return _stereo_normalize(doc)
    if protocol==STEREO_BATCH:return _stereo_batch_normalize(doc)
    if protocol==STEREO_COMPARE:return _stereo_comparison_normalize(doc)
    if protocol==STEREO_COMPARE_BATCH:return _stereo_comparison_batch_normalize(doc)
    if protocol==BATCH_COMPARE:return _batch_normalize(doc,comparison=True)
    return _batch_normalize(doc,comparison=False)


_STYLE="""
:root{color-scheme:light;--ink:#1c2a3a;--muted:#516275;--accent:#0b617b;
--paper:#fff;--surface:#f4f7fa;--line:#d7e0e8;--success:#146c53;--error:#9b303b}
*{box-sizing:border-box}html{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;
font-size:16px;color:var(--ink);background:var(--surface)}body{margin:0}
main{max-width:1100px;margin:auto;padding:2.25rem 1rem 3rem}
h1{font-size:clamp(1.8rem,3.5vw,2.75rem);line-height:1.12;margin:.8rem 0}
h2{font-size:1.16rem;margin:0 0 .9rem;color:var(--ink)}
p{line-height:1.6}.eyebrow{letter-spacing:.14em;text-transform:uppercase;font-weight:700;
font-size:.76rem;color:var(--accent)}.subtitle,.note{color:var(--muted)}
section{background:var(--paper);border:1px solid var(--line);border-radius:14px;
box-shadow:0 4px 20px #1e32440b;padding:1.25rem;margin:1.1rem 0;overflow:auto}
.top{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap}
.status{font-weight:700;border-radius:999px;padding:.35rem .8rem;background:#e8f7f1;
color:var(--success);white-space:nowrap}.status.failed{color:var(--error);background:#ffeef0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem}
.cards section{margin:0}.metric{display:flex;justify-content:space-between;border-bottom:1px solid var(--line);
padding:.6rem 0;gap:1rem}.metric:last-child{border-bottom:0}.metric strong{text-align:right}
.metric span{color:var(--muted)}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{text-align:left;background:var(--surface);font-weight:700}th,td{padding:.7rem .7rem;
vertical-align:top;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
tr:last-child td{border-bottom:0}.hash{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;
font-size:.82rem;word-break:break-all}.eyebrow:focus-visible,a:focus-visible{outline:3px solid var(--accent)}
footer{font-size:.88rem;color:var(--muted);margin-top:2rem}
@media(max-width:600px){main{padding:1.2rem .6rem 2rem}section{padding:1rem}}
@media print{html{background:white}main{max-width:none}section{box-shadow:none;
break-inside:avoid}.status{border:1px solid currentColor}}
"""


def _panel_html(panel:ReportPanel):
    rows="".join('<div class="metric"><span>'+_escaped(k)+'</span><strong>'+_escaped(v)+
                 '</strong></div>' for k,v in panel.rows)
    return '<section><h2>'+_escaped(panel.title)+'</h2>'+rows+'</section>'


def _table_html(table:ReportTable):
    head=''.join('<th scope="col">'+_escaped(k)+'</th>' for k in table.columns)
    if table.rows:
        rows=''.join('<tr>'+''.join('<td>'+_escaped(v)+'</td>' for v in row)+'</tr>'
                     for row in table.rows)
    else:
        rows='<tr><td colspan="'+str(len(table.columns))+'">No numerical findings</td></tr>'
    return ('<section><h2>'+_escaped(table.title)+'</h2><table><thead><tr>'+head+
            '</tr></thead><tbody>'+rows+'</tbody></table></section>')


def render_verified_report_html(doc,*,report_sha256:str)->str:
    """Render a self-contained escaped HTML document from trusted parsed JSON."""
    _hash(report_sha256)
    view=normalize_report(doc)
    status='Passed numerical checks' if view.passed else 'Numerical findings'
    status_class='status' if view.passed else 'status failed'
    provenance=''.join('<div class="metric"><span>'+_escaped(name)+
        '</span><strong class="hash">'+_escaped(value)+'</strong></div>'
        for name,value in view.source_hashes)
    panels=''.join(_panel_html(p) for p in view.panels)
    tables=''.join(_table_html(t) for t in view.tables)
    title=_escaped(view.title)
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "style-src 'unsafe-inline'; img-src 'none'; script-src 'none'; form-action 'none'; "
        'base-uri \'none\'; object-src \'none\'">'
        '<title>Sonumio · '+title+'</title><style>'+_STYLE+'</style></head><body>'
        '<main><header><div class="eyebrow">Sonumio / Offline QA Report</div>'
        '<div class="top"><div><h1>'+title+'</h1><p class="subtitle">'+
        _escaped(view.subtitle)+'</p></div><span class="'+status_class+'">'+
        _escaped(status)+'</span></div></header><section aria-label="Source provenance">'
        '<h2>Reported source identity</h2>'+provenance+'</section>'
        '<div class="cards">'+panels+'</div>'+tables+
        '<section><h2>Verification scope</h2><p class="note">'+
        _escaped(view.provenance_note)+'</p><div class="metric"><span>Trusted JSON report SHA256</span>'
        '<strong class="hash">'+_escaped(report_sha256)+'</strong></div></section>'
        '<footer>Generated locally from SHA256-pinned Sonumio JSON. '
        'No external resources, JavaScript, model inference or audio writes.</footer>'
        '</main></body></html>')


def render_pinned_report_json(raw:bytes,*,expected_sha256:str)->str:
    document=parse_pinned_report_json(raw,expected_sha256=expected_sha256)
    return render_verified_report_html(document,report_sha256=expected_sha256)
