#!/usr/bin/env python3
"""Generate a standalone, board-free interactive report from Wall open-loop artifacts.

Only NumPy and the Python standard library are required. The output embeds its
data, SVG chart renderer, styles and controls; opening it needs no web server or
network connection. Absolute actions are compared with recorded GT. Raw 26-D
relative predictions are shown without inventing a GT representation.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import sys
from typing import Any

if __name__ == "__main__" and "--check-config" in sys.argv[1:]:
    # Configuration probe: answer before NumPy (unavailable under python -S).
    print("configuration OK: wall_openloop_html board-free report generator")
    raise SystemExit(0)

import numpy as np

try:
    from wall_openloop_reporting import build_openloop_report
except ModuleNotFoundError:
    from examples.wall_openloop_reporting import build_openloop_report


ABS14_LABELS = tuple(
    f"{side}_{component}"
    for side in ("left", "right")
    for component in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
)
REL26_LABELS = tuple(
    f"{side}_{component}"
    for side in ("left", "right")
    for component in ("delta_x", "delta_y", "delta_z", "rot6_0", "rot6_1", "rot6_2", "rot6_3", "rot6_4", "rot6_5", "gripper")
) + ("velocity_decomposed_0", "velocity_decomposed_1", "velocity_decomposed_2", "height", "head_action_0", "head_action_1")
_ARTIFACTS = ("report.json", "meta.json", "segments.json", "pred_abs14.npy", "gt_abs14.npy", "time.npy", "pred_relative26.npy")


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _finite_array(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    value = np.load(path, allow_pickle=False)
    if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
        raise ValueError(f"{path.name} must contain finite numeric values with shape {shape}; got {value.shape}")
    return value


def load_report(run_dir: Path | str) -> dict[str, Any]:
    """Validate alignment and return only the data needed by the local report."""
    run_dir = Path(run_dir)
    records = {name: json.loads((run_dir / name).read_text(encoding="utf-8")) for name in _ARTIFACTS[:3]}
    report, meta, segments = (records[name] for name in _ARTIFACTS[:3])
    if not isinstance(report, dict) or not isinstance(meta, dict) or not isinstance(segments, list) or not segments:
        raise ValueError("report/meta must be mappings and segments must be a nonempty list")
    if report.get("status") != "complete" or meta.get("status") != "complete":
        raise ValueError("only complete runs can produce an HTML report")
    rebuilt = build_openloop_report(meta, segments)
    for field in ("requests", "action_horizon", "evaluated_frames"):
        if report.get(field) != rebuilt[field]:
            raise ValueError(f"report {field} disagrees with measured segments")
    if report.get("performance", {}).get("request_phases") != rebuilt["performance"]["request_phases"]:
        raise ValueError("report request phases disagree with Graph counters")
    if report.get("accuracy", {}).get("metrics") != rebuilt["accuracy"]["metrics"]:
        raise ValueError("report accuracy disagrees with meta metrics")
    horizon = _integer(meta.get("action_horizon"), "action_horizon", 1)
    offset = _integer(meta.get("prediction_frame_offset"), "prediction_frame_offset")
    rows = rebuilt["evaluated_frames"]
    if meta.get("model_requests", len(segments)) != len(segments) or meta.get("action_dim", 26) != 26:
        raise ValueError("meta request count/action_dim disagree with recorded predictions")
    pred = _finite_array(run_dir / "pred_abs14.npy", (rows, 14)).astype(np.float64)
    gt = _finite_array(run_dir / "gt_abs14.npy", (rows, 14)).astype(np.float64)
    frames = _finite_array(run_dir / "time.npy", (rows,))
    if frames.dtype.kind not in "iu" or (frames < 0).any():
        raise ValueError("time.npy must contain nonnegative integer recorded frame indices")
    raw = _finite_array(run_dir / "pred_relative26.npy", (len(segments), horizon, 26))
    mask = np.asarray(meta.get("dof_mask"))
    if mask.shape != (26,) or mask.dtype.kind not in "iuf" or not np.isin(mask, (0, 1)).all():
        raise ValueError("dof_mask must have 26 binary numeric values")
    pieces, breaks, requests = [], [0], []
    cursor, previous_stop, previous_event = 0, None, None
    for index, segment in enumerate(segments):
        if _integer(segment.get("request_idx"), f"request {index} index") != index:
            raise ValueError("segment request indices must be sequential, matching raw prediction chunks")
        start = _integer(segment.get("start"), f"request {index} start")
        stop = _integer(segment.get("stop"), f"request {index} stop", 1)
        steps = _integer(segment.get("prediction_steps", segment.get("eval_steps")), f"request {index} prediction_steps", 1)
        event = _integer(segment.get("event_idx"), f"request {index} event_idx")
        if steps > horizon or stop - start != steps or segment.get("eval_steps", steps) != steps:
            raise ValueError(f"request {index} has inconsistent prediction/evaluation bounds")
        gt_start = _integer(segment.get("gt_start"), f"request {index} gt_start")
        gt_stop = _integer(segment.get("gt_stop"), f"request {index} gt_stop", 1)
        if gt_start != start + offset or gt_stop != gt_start + steps:
            raise ValueError(f"request {index} GT bounds disagree with observation offset")
        if "recorded_frames" in meta and gt_stop > _integer(meta["recorded_frames"], "recorded_frames", 1):
            raise ValueError(f"request {index} GT bounds exceed recorded frame count")
        expected = np.arange(gt_start, gt_stop, dtype=np.int64)
        if not np.array_equal(frames[cursor : cursor + steps], expected):
            raise ValueError(f"time.npy does not align with request {index} GT frames")
        if index and (event != previous_event or gt_start != previous_stop):
            breaks.append(cursor)
        if previous_stop is not None and gt_start < previous_stop:
            raise ValueError("evaluated frame intervals must be ordered without overlap")
        pieces.append(raw[index, :steps])  # Exclude unevaluated tail predictions.
        request = {"index": index, "anchor": start, "steps": steps, "milliseconds": float(segment["seconds"]) * 1000, "phase": rebuilt["performance"]["request_phases"][index]}
        for key in ("position_mae", "rotation_geodesic_deg", "gripper_mae"):
            value = segment.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0):
                raise ValueError(f"request {index} {key} must be finite and nonnegative")
            request[key] = value
        requests.append(request)
        cursor += steps
        previous_stop, previous_event = gt_stop, event
    if cursor != rows:
        raise ValueError("segment row count disagrees with evaluated frames")
    error = pred - gt
    statistics = [{"label": label, "mae": float(np.abs(error[:, i]).mean()), "rmse": float(np.sqrt(np.square(error[:, i]).mean())), "max_abs": float(np.abs(error[:, i]).max())} for i, label in enumerate(ABS14_LABELS)]
    if not all(np.isfinite(item[key]) for item in statistics for key in ("mae", "rmse", "max_abs")):
        raise ValueError("derived per-action errors must be finite")
    graphs = []
    for name, cache in (meta.get("final_graph") or segments[-1].get("graph") or {}).items():
        if not isinstance(cache, dict):
            continue
        graphs.append({"component": name, "size": cache.get("size"), "invariant_ok": cache.get("invariant_ok"), "replays": cache.get("replays"), "recaptures": cache.get("recaptures"), "entries": [{key: entry.get(key) for key in ("kernel_count", "segment_count", "replay_count", "recapture_count")} for entry in cache.get("entries", [])]})
    provenance = meta.get("provenance", {})
    receipt = {"run_id": meta.get("run_id"), "checkpoint": str(meta.get("checkpoint", "")), "episode": str(meta.get("episode", "")), "robot_id": str(meta.get("robot_id", "")), "protocol": str(meta.get("evaluation_protocol", "")), "profile": str(meta.get("checkpoint_profile", "")), "steps": meta.get("num_inference_steps"), "source_git": provenance.get("rhinoforge_source", {}).get("git_head"), "source_workspace_sha256": provenance.get("rhinoforge_source", {}).get("workspace_sha256"), "extension_sha256": provenance.get("extension", {}).get("sha256"), "checkpoint_tensor_manifest_sha256": provenance.get("checkpoint_tensor_manifest_sha256"), "flow_noise_sha256": meta.get("flow_noise", {}).get("value_sha256"), "source_operator_libraries_sha256": list(provenance.get("loaded_source_operator_libraries", {}).values()), "artifact_sha256": {name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest() for name in _ARTIFACTS}}
    image_path = run_dir / "openloop_abs14.png"
    image = None
    if image_path.is_file():
        encoded = image_path.read_bytes()
        if not encoded.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("openloop_abs14.png is not a PNG image")
        image = "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
        receipt["artifact_sha256"]["openloop_abs14.png"] = hashlib.sha256(encoded).hexdigest()
    return {"schema": "wall-openloop-html-v1", "summary": rebuilt, "receipt": receipt, "frames": frames.tolist(), "breaks": breaks, "pred": pred.T.tolist(), "gt": gt.T.tolist(), "raw": np.concatenate(pieces).T.tolist(), "mask": mask.tolist(), "absolute_labels": ABS14_LABELS, "relative_labels": REL26_LABELS, "statistics": statistics, "requests": requests, "graphs": graphs, "standard_plot": image}


def _script_json(value: Any) -> str:
    # The data live in a script element; HTML escaping alone cannot secure it.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_html(data: dict[str, Any]) -> str:
    title = html.escape(str(data["receipt"]["episode"]))
    before, _, after = _HTML.partition("__DATA__")
    return before.replace("__EPISODE__", title, 1) + _script_json(data) + after


def write_html(run_dir: Path | str, output: Path | str | None = None, *, force: bool = False) -> Path:
    run_dir = Path(run_dir)
    output = Path(output) if output is not None else run_dir / "openloop_report.html"
    document = render_html(load_report(run_dir))
    # Exclusive create protects existing user reports by default.
    with output.open("w" if force else "x", encoding="utf-8") as stream:
        stream.write(document)
    return output


_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wall Openloop · __EPISODE__</title>
<style>
:root{color-scheme:light;--ink:#193047;--muted:#60758a;--blue:#3276da;--red:#e25664;--amber:#ba7608;--line:#dde6ef}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:14px/1.6 system-ui,-apple-system,"Noto Sans CJK SC",sans-serif}main{max-width:1320px;padding:28px 24px 60px;margin:auto}header{margin-bottom:24px}h1{font-size:30px;margin:0 0 4px;letter-spacing:-.6px}h2{font-size:20px;margin:0 0 12px}h3{font-size:15px;margin:0}p{margin:7px 0}.muted{color:var(--muted)}.tag{display:inline-block;border-radius:20px;background:#e3edfc;color:#2560a9;padding:3px 11px;font-size:12px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px}.card,section{border:1px solid var(--line);border-radius:14px;background:white;box-shadow:0 2px 8px #14324a04}.card{padding:15px 17px}.value{font-size:27px;font-weight:650;letter-spacing:-.5px}.unit{font-size:12px;color:var(--muted)}section{padding:22px;margin-bottom:20px}.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.controls label{display:flex;align-items:center;gap:6px}select,button,input[type=number]{font:inherit;border:1px solid #cbd6e3;background:white;color:var(--ink);border-radius:7px;padding:6px 9px}button{cursor:pointer}button:hover{background:#edf3fc}select{max-width:100%}input[type=number]{width:90px}input[type=range]{accent-color:var(--blue);width:170px}.range{margin-top:8px}.chart{position:relative;min-width:0}.chart svg{width:100%;height:340px;display:block;touch-action:none;user-select:none}.chart .hint{position:absolute;right:10px;top:0;font-size:11px;color:var(--muted)}.tooltip{position:absolute;z-index:2;pointer-events:none;white-space:pre;background:#172f47ed;color:white;padding:8px 10px;border-radius:7px;font-size:12px;display:none}.legend{display:flex;gap:18px;margin:12px 0 2px}.legend label{cursor:pointer}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}.minis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:14px}.mini{border:1px solid var(--line);border-radius:9px;padding:9px;cursor:pointer;overflow:hidden}.mini:hover{border-color:var(--blue)}.mini svg{height:105px;width:100%;display:block}.mini span{font-size:12px}.mini.active{border-color:var(--blue);background:#f4f8ff}.split{display:grid;grid-template-columns:1.3fr 1fr;gap:18px}.split section{min-width:0}.smallchart svg{height:270px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid #e8edf3;text-align:left;padding:7px 9px;font-size:12px}th{background:#f5f8fb;color:var(--muted)}td.num{text-align:right}.scroll{overflow:auto}details{margin-top:14px}summary{cursor:pointer;font-weight:600}.notice{background:#f4f7fb;border-radius:8px;padding:10px 13px;font-size:12px}.receipt td{overflow-wrap:anywhere}.receipt td:first-child{white-space:nowrap;color:var(--muted)}.error-unit{color:var(--amber)}footer{font-size:12px;color:var(--muted)}@media(max-width:800px){main{padding:18px 12px}.cards,.minis{grid-template-columns:repeat(2,1fr)}.split{grid-template-columns:1fr}section{padding:16px}.chart svg{height:280px}}
</style></head><body><main>
<header><span class="tag">WALL / OPENLOOP / OFFLINE</span><h1>分拣开环评估</h1><div class="muted" id="episode"></div><p class="muted">记录动作对照 · 独立动作曲线 · 请求延时 · Graph 运行证据</p></header>
<div class="cards" id="cards"></div>
<section><h2>Action 曲线</h2><div class="controls"><label>动作空间 <select id="space"><option value="absolute">绝对动作 14 维 · 预测 / GT</option><option value="relative">原始相对动作 26 维 · 仅预测</option></select></label><label>Action <select id="dimension"></select></label><label>视图 <select id="view"><option value="values">动作数值</option><option value="error">误差：预测 − GT</option></select></label><button id="reset">恢复全部 frame</button></div>
<p id="action-note" class="muted"></p><div class="legend" id="legend"></div><div id="action-chart" class="chart"><div class="hint">滚轮缩放 · 拖动平移 · 悬停读数</div><svg role="img" aria-label="Action line chart"></svg><div class="tooltip"></div></div>
<div class="controls range"><label>起点 <input id="from" type="number"><input id="from-range" type="range" aria-label="起点 frame"></label><label>终点 <input id="to" type="number"><input id="to-range" type="range" aria-label="终点 frame"></label><span id="window" class="muted"></span></div>
<details open id="all-actions"><summary id="all-label">全部 14 维预览（点击切换大图）</summary><div class="minis" id="minis"></div></details>
<div class="notice">横轴为真实记录 frame 索引，预测按每个请求的 GT 区间对齐；最后一个请求仅显示实际评估行。跨事件或不连续 frame 断开曲线。视频 20 FPS 不是控制频率，不用于换算时间。原始 26 维旋转为 6D 表示，不能作为 Euler 角解读；未提供该空间的 GT。</div></section>
<div class="split"><section><h2>请求推理延时</h2><div class="controls"><label>显示 <select id="latency-filter"><option value="replay">仅 REPLAY</option><option value="all">全部请求（含 capture）</option></select></label><label>图表 <select id="latency-kind"><option value="line">逐请求曲线</option><option value="histogram">延时分布</option></select></label></div><div id="latency-chart" class="chart smallchart"><svg role="img" aria-label="Request latency chart"></svg><div class="tooltip"></div></div><div id="latency-summary" class="muted"></div><p class="notice" id="timing-boundary"></p></section>
<section><h2>逐请求开环误差</h2><label>指标 <select id="metric"><option value="position_mae">位置 MAE · 原始记录单位</option><option value="rotation_geodesic_deg">旋转测地角 · degree</option><option value="gripper_mae">夹爪 MAE · 原始记录单位</option></select></label><div id="metric-chart" class="chart smallchart"><svg role="img" aria-label="Per-request precision chart"></svg><div class="tooltip"></div></div><p class="muted">每个点使用日志已记录的该请求指标。三项指标分别显示，避免混合单位；平均精度以全部有效 frame 为基准。</p></section></div>
<section><h2>每个绝对 Action 的误差</h2><p class="muted">MAE / RMSE / 最大绝对误差由全部有效行重新计算。Euler 分量误差是未包裹的数值差，不能替代旋转测地角；不同单位不合并排名。</p><div class="scroll"><table id="statistics"><thead><tr><th>Action</th><th>单位</th><th>MAE</th><th>RMSE</th><th>最大绝对误差</th></tr></thead><tbody></tbody></table></div></section>
<section><details><summary>完整 14 维标准图（展开 / 打印）</summary><p class="muted">原始 matplotlib 导出，保持记录的全部动作曲线。横轴是记录 frame 索引；图中 media FPS 标签仅指视频编码速率，不能视为控制频率。Euler 角分量单位 rad；位置 / 夹爪为原始记录单位。</p><div id="standard-plot"></div></details></section>
<section><h2>Graph 与复现信息</h2><div class="scroll"><table id="graphs"><thead><tr><th>组件</th><th>缓存数</th><th>Invariant</th><th>Replay</th><th>Recapture</th><th>Kernel / 物理段（逐 entry）</th></tr></thead><tbody></tbody></table></div><details><summary>运行与输入指纹</summary><table class="receipt" id="receipt"><tbody></tbody></table></details></section>
<footer>本报告完全离线，不导入设备运行时。开环精度是与记录动作的误差，不等同于真机闭环分拣成功率。未嵌入设备地址、激活数据或硬件 trace。</footer>
</main><script id="report-data" type="application/json">__DATA__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('report-data').textContent),S=D.summary,$=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
const fmt=(x,d=4)=>x==null?'N/A':Number(x).toLocaleString('en-US',{maximumFractionDigits:d}),text=(node,value)=>node.textContent=String(value??'N/A');
function el(tag,attrs={},content){const n=document.createElementNS(NS,tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(content!==undefined)n.textContent=content;return n}
function cell(row,value,cls=''){let n=document.createElement('td');n.className=cls;text(n,value);row.append(n)}
text($('episode'),D.receipt.episode);
if(D.standard_plot){const image=document.createElement('img');image.src=D.standard_plot;image.alt='完整 absolute14 GT 与 RPU 预测标准图';image.style.maxWidth='100%';$('standard-plot').append(image)}else text($('standard-plot'),'本次运行未提供 openloop_abs14.png；上方交互式 14 维曲线仍可使用。');
const replay=S.performance.replay_only,metrics=S.accuracy.metrics;
for(const [label,value,unit,extra]of [['有效评估 frames',S.evaluated_frames,'记录 frame',S.requests+' 次请求 · H='+S.action_horizon],['位置 MAE',metrics.position_mae,'原始记录单位','旋转 '+fmt(metrics.rotation_geodesic_deg)+'° · 夹爪 '+fmt(metrics.gripper_mae)],['REPLAY 平均延时',replay.mean_seconds==null?null:replay.mean_seconds*1000,'ms','P95 '+fmt(replay.p95_seconds==null?null:replay.p95_seconds*1000,2)+' ms'],['REPLAY 吞吐',replay.requests_per_second,'requests / s',replay.requests+' 次 REPLAY · capture '+S.performance.capture_request_indices.length]]){const c=document.createElement('div');c.className='card';const l=document.createElement('div');l.className='muted';text(l,label);const v=document.createElement('div');v.className='value';text(v,fmt(value));const u=document.createElement('div');u.className='unit';text(u,unit);const e=document.createElement('div');e.className='unit';text(e,extra);c.append(l,v,u,e);$('cards').append(c)}
text($('timing-boundary'),'计时：host 预处理 + Vision + Prefill + Action + 输出；不含视频解码、GT 对比、日志与文件写入。安装 '+fmt(S.startup.install_seconds,2)+' s；首请求 '+fmt(S.performance.first_request_seconds*1000,2)+' ms。'+(S.performance.latency_is_diagnostic_only?'本次开启 profiling，延时仅作诊断。':'未开启 profiling。'));
function unit(i){return i%7>=3&&i%7<=5?'rad · Euler 分量':'原始记录单位'}
for(let i=0;i<D.statistics.length;i++){const r=document.createElement('tr'),s=D.statistics[i];cell(r,i+' · '+s.label);cell(r,unit(i));for(const k of ['mae','rmse','max_abs'])cell(r,fmt(s[k],6),'num');$('statistics').tBodies[0].append(r)}
for(const g of D.graphs){const r=document.createElement('tr');for(const v of [g.component,g.size,g.invariant_ok===true?'通过':'未通过 / 未记录',g.replays,g.recaptures,g.entries.map(e=>e.kernel_count+' / '+e.segment_count).join('; ')])cell(r,v);$('graphs').tBodies[0].append(r)}
for(const [k,v]of Object.entries(D.receipt)){const r=document.createElement('tr');cell(r,k);cell(r,typeof v==='object'?JSON.stringify(v):v);$('receipt').tBodies[0].append(r)}
// SVG renderer: data are paths with explicit breaks, never interpolated over events.
function chart(container,x,series,opt={}){
 const svg=container.querySelector('svg'),mini=!!opt.mini,w=mini?310:960,h=mini?120:330,p=mini?{l:5,r:5,t:4,b:7}:{l:73,r:18,t:18,b:47};svg.setAttribute('viewBox',`0 0 ${w} ${h}`);svg.replaceChildren();
 const low=opt.low??Math.min(...x),high=opt.high??Math.max(...x),selected=[];for(let i=0;i<x.length;i++)if(x[i]>=low&&x[i]<=high)selected.push(i);
 let ymin=Infinity,ymax=-Infinity;for(const s of series)for(const i of selected){const v=s.y[i];if(v!=null&&Number.isFinite(v)){ymin=Math.min(ymin,v);ymax=Math.max(ymax,v)}}
 if(!Number.isFinite(ymin)){svg.append(el('text',{x:w/2,y:h/2,'text-anchor':'middle',fill:'#60758a'},'该范围没有可用数据'));return}
 if(opt.bars)ymin=Math.min(0,ymin);const margin=(ymax-ymin||Math.max(Math.abs(ymin)*.1,.01))*.1;ymin-=margin;ymax+=margin;
 const sx=v=>p.l+(v-low)/(high-low||1)*(w-p.l-p.r),sy=v=>h-p.b-(v-ymin)/(ymax-ymin)*(h-p.t-p.b);
 if(!mini){for(let j=0;j<=4;j++){const yy=p.t+j*(h-p.t-p.b)/4,v=ymax-j*(ymax-ymin)/4;svg.append(el('line',{x1:p.l,x2:w-p.r,y1:yy,y2:yy,stroke:'#e4eaf1'}));svg.append(el('text',{x:p.l-9,y:yy+4,'text-anchor':'end',fill:'#60758a','font-size':11},fmt(v,4)))}for(let j=0;j<=5;j++){const xx=p.l+j*(w-p.l-p.r)/5;svg.append(el('text',{x:xx,y:h-p.b+21,'text-anchor':'middle',fill:'#60758a','font-size':11},fmt(low+j*(high-low)/5,0)))}svg.append(el('text',{x:(w+p.l-p.r)/2,y:h-7,'text-anchor':'middle',fill:'#60758a','font-size':12},opt.xlabel||'记录 frame 索引'));}
 const breaks=new Set(opt.breaks||[]);
 for(const s of series){if(opt.bars){const width=(w-p.l-p.r)/Math.max(1,selected.length)*.85;for(const i of selected)if(s.y[i]!=null)svg.append(el('rect',{x:sx(x[i])-width/2,y:sy(s.y[i]),width,height:Math.max(0,sy(0)-sy(s.y[i])),fill:s.color}));continue}let path='',connected=false;for(const i of selected){const v=s.y[i];if(v==null||!Number.isFinite(v)){connected=false;continue}if(breaks.has(i))connected=false;path+=(connected?'L':'M')+sx(x[i]).toFixed(2)+','+sy(v).toFixed(2);connected=true}svg.append(el('path',{d:path,fill:'none',stroke:s.color,'stroke-width':mini?1.35:1.8,'stroke-dasharray':s.dashed?'5 3':'none'}));if(opt.points)for(const i of selected)if(s.y[i]!=null)svg.append(el('circle',{cx:sx(x[i]),cy:sy(s.y[i]),r:3,fill:s.color}));}
 if(mini)return;
 const cursor=el('line',{x1:0,x2:0,y1:p.t,y2:h-p.b,stroke:'#8496aa','stroke-dasharray':'3 3',visibility:'hidden'});svg.append(cursor);
 const tooltip=container.querySelector('.tooltip');svg.onpointermove=e=>{const b=svg.getBoundingClientRect(),vx=(e.clientX-b.left)/b.width*w,frame=low+(vx-p.l)/(w-p.l-p.r)*(high-low);let best=-1,dist=Infinity;for(const i of selected){const d=Math.abs(x[i]-frame);if(d<dist){dist=d;best=i}}if(best<0)return;cursor.setAttribute('x1',sx(x[best]));cursor.setAttribute('x2',sx(x[best]));cursor.setAttribute('visibility','visible');text(tooltip,(opt.xlabel||'frame')+': '+x[best]+'\n'+series.map(s=>s.name+': '+fmt(s.y[best],6)).join('\n')+(opt.extra?opt.extra(best):''));tooltip.style.display='block';tooltip.style.left=Math.min(Math.max(0,e.clientX-b.left+12),Math.max(0,b.width-235))+'px';tooltip.style.top='24px'};svg.onpointerleave=()=>{cursor.setAttribute('visibility','hidden');tooltip.style.display='none'};
}
const state={space:'absolute',dim:0,view:'values',low:D.frames[0],high:D.frames.at(-1),showPred:true,showGT:true};
function actionSeries(i){if(state.space==='relative')return[{name:'RPU prediction',y:D.raw[i],color:'#3276da'}];if(state.view==='error')return[{name:'prediction − GT',y:D.pred[i].map((v,j)=>v-D.gt[i][j]),color:'#ba7608'}];const a=[];if(state.showGT)a.push({name:'recorded GT',y:D.gt[i],color:'#3276da'});if(state.showPred)a.push({name:'RPU prediction',y:D.pred[i],color:'#e25664',dashed:true});return a}
function renderAction(){const abs=state.space==='absolute',labels=abs?D.absolute_labels:D.relative_labels;$('view').disabled=!abs;const i=state.dim;text($('action-note'),i+' · '+labels[i]+' — '+(abs?unit(i)+(state.view==='error'?'；Euler 误差不做 ±π 包裹':''):((i%10>=3&&i%10<=8&&i<20)?'6D 旋转分量，无量纲': '原始物理相对输出；未假定长度或夹爪单位')+'；无该空间 GT'+(D.mask[i]===0?'；dof_mask=0，未启用':'')));chart($('action-chart'),D.frames,actionSeries(i),{low:state.low,high:state.high,breaks:D.breaks});for(const id of ['from','from-range'])$(id).value=state.low;for(const id of ['to','to-range'])$(id).value=state.high;text($('window'),fmt(state.low,0)+' → '+fmt(state.high,0));$('legend').replaceChildren();if(abs&&state.view==='values'){for(const [key,label,color]of [['showGT','recorded GT','#3276da'],['showPred','RPU prediction','#e25664']]){const l=document.createElement('label'),input=document.createElement('input');input.type='checkbox';input.checked=state[key];input.onchange=()=>{state[key]=input.checked;renderAction()};const span=document.createElement('span');span.className='dot';span.style.background=color;l.append(input,span,document.createTextNode(label));$('legend').append(l)}}else text($('legend'),abs?'误差 = 预测 − GT':'RPU prediction · 无 GT');document.querySelectorAll('.mini').forEach((m,j)=>m.classList.toggle('active',j===i));}
function renderMinis(){const labels=state.space==='absolute'?D.absolute_labels:D.relative_labels;text($('all-label'),'全部 '+labels.length+' 维预览（点击切换大图）');$('minis').replaceChildren();for(let i=0;i<labels.length;i++){const c=document.createElement('div');c.className='mini';const l=document.createElement('span');text(l,i+' · '+labels[i]+(state.space==='relative'&&D.mask[i]===0?' · 未启用':''));c.append(l,el('svg'));c.onclick=()=>{state.dim=i;$('dimension').value=i;renderAction();$('action-chart').scrollIntoView({block:'center',behavior:'smooth'})};$('minis').append(c);chart(c,D.frames,actionSeries(i),{mini:true,breaks:D.breaks});}}
function chooseSpace(){state.space=$('space').value;state.dim=0;state.view='values';$('view').value='values';$('dimension').replaceChildren();const labels=state.space==='absolute'?D.absolute_labels:D.relative_labels;labels.forEach((name,i)=>{let o=document.createElement('option');o.value=i;text(o,i+' · '+name+(state.space==='relative'&&D.mask[i]===0?' · 未启用':''));$('dimension').append(o)});$('all-actions').open=state.space==='absolute';renderMinis();renderAction()}
$('space').onchange=chooseSpace;$('dimension').onchange=()=>{state.dim=Number($('dimension').value);renderAction()};$('view').onchange=()=>{state.view=$('view').value;renderMinis();renderAction()};
const first=D.frames[0],last=D.frames.at(-1);for(const id of ['from','to','from-range','to-range']){const node=$(id);node.min=first;node.max=last;node.step=1;node.oninput=()=>{const value=Number(node.value);if(!Number.isFinite(value))return;if(id.startsWith('from'))state.low=Math.min(state.high,Math.max(first,Math.round(value)));else state.high=Math.max(state.low,Math.min(last,Math.round(value)));renderAction()}}
function setWindow(low,high){const width=Math.min(last-first,Math.max(1,high-low));low=Math.max(first,Math.min(last-width,low));state.low=Math.round(low);state.high=Math.min(last,Math.round(low+width));renderAction()}
$('reset').onclick=()=>{state.low=first;state.high=last;renderAction()};const actionSVG=$('action-chart').querySelector('svg');actionSVG.addEventListener('wheel',e=>{e.preventDefault();const b=actionSVG.getBoundingClientRect(),t=Math.max(0,Math.min(1,(e.clientX-b.left)/b.width)),span=state.high-state.low,center=state.low+t*span,scale=e.deltaY>0?1.25:.8;setWindow(center-t*span*scale,center+(1-t)*span*scale)},{passive:false});let drag=null;actionSVG.addEventListener('pointerdown',e=>{if(e.button!==0)return;drag={x:e.clientX,low:state.low,high:state.high};actionSVG.setPointerCapture(e.pointerId)});actionSVG.addEventListener('pointermove',e=>{if(!drag)return;const dx=(e.clientX-drag.x)/actionSVG.getBoundingClientRect().width*(drag.high-drag.low);setWindow(drag.low-dx,drag.high-dx)});actionSVG.addEventListener('pointerup',()=>drag=null);actionSVG.addEventListener('pointercancel',()=>drag=null);
function latency(){const req=D.requests.filter(r=>$('latency-filter').value==='all'||r.phase==='replay'),ms=req.map(r=>r.milliseconds);if(!req.length){text($('latency-summary'),'无可用 REPLAY 请求');chart($('latency-chart'),[0],[{name:'ms',y:[null],color:'#3276da'}]);return}if($('latency-kind').value==='histogram'){const lo=Math.min(...ms),hi=Math.max(...ms),bins=Math.min(20,Math.max(1,Math.ceil(Math.sqrt(ms.length)))),step=(hi-lo||1)/bins,counts=Array(bins).fill(0),x=counts.map((_,i)=>lo+(i+.5)*step);ms.forEach(v=>counts[Math.min(bins-1,Math.floor((v-lo)/step))]++);chart($('latency-chart'),x,[{name:'请求数',y:counts,color:'#3276da'}],{bars:true,low:lo,high:hi>lo?hi:lo+1,xlabel:'延时 bin 中心 (ms)'});}else{const phases=['capture','replay','unknown'],colors=['#e25664','#3276da','#ba7608'];chart($('latency-chart'),req.map(r=>r.index),phases.map((p,i)=>({name:p,y:req.map(r=>r.phase===p?r.milliseconds:null),color:colors[i]})),{points:true,xlabel:'请求 index',extra:i=>'\nphase: '+req[i].phase+' · anchor: '+req[i].anchor+' · 有效行: '+req[i].steps});}const mean=ms.reduce((a,b)=>a+b,0)/ms.length;const sorted=[...ms].sort((a,b)=>a-b),q=p=>{let x=(sorted.length-1)*p,l=Math.floor(x);return sorted[l]+(sorted[Math.ceil(x)]-sorted[l])*(x-l)};text($('latency-summary'),req.length+' 请求 · mean '+fmt(mean,2)+' ms · P50 '+fmt(q(.5),2)+' ms · P95 '+fmt(q(.95),2)+' ms · capture 红色 / replay 蓝色 / unknown 黄色');}
function precision(){const key=$('metric').value;chart($('metric-chart'),D.requests.map(r=>r.index),[{name:key,y:D.requests.map(r=>r[key]),color:'#3276da'}],{xlabel:'请求 index',extra:i=>'\nanchor: '+D.requests[i].anchor+' · 有效行: '+D.requests[i].steps});}
$('latency-filter').onchange=latency;$('latency-kind').onchange=latency;$('metric').onchange=precision;chooseSpace();latency();precision();
</script></body></html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="default: RUN_DIR/openloop_report.html")
    parser.add_argument("--force", action="store_true", help="explicitly allow replacing an existing HTML report")
    args = parser.parse_args()
    try:
        output = write_html(args.run_dir, args.output, force=args.force)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"openloop HTML: {exc}\n")
    print(f"Open-loop HTML: {output.resolve()}")


if __name__ == "__main__":
    main()
