"""Episode progress, worker supervision and local monitoring dashboard."""
import json
import os
import signal
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.parse import parse_qs, quote, unquote, urlsplit
from hazardtwin3d.evaluation.settings import SIM_TIME_S


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class EpisodeProgress:
    def __init__(self, directory, task, settings):
        self.directory = Path(directory)
        self.started = time.monotonic()
        self.state = dict(task_id=task["task_id"], case_id=task["case_id"],
            instruction=task["instruction"], duration_s=settings["duration_s"], sim_time_s=0,
            physics_steps=0, policy_queries=0, phase="loading", evidence_status="pending",
            complete=False, previews={}, video_frames=0, phase_started_at=time.time())
        self.update("正在加载仿真场景")

    def update(self, message=None, **fields):
        if "phase" in fields and fields["phase"] != self.state["phase"]:
            self.state["phase_started_at"] = time.time()
        self.state.update(fields)
        self.state["updated_at"] = time.time()
        self.state["wall_time_s"] = time.monotonic() - self.started
        write_json(self.directory / "progress.json", self.state)
        if message:
            event = {"timestamp": datetime.now(timezone.utc).isoformat(),
                     "message": message, "phase": self.state["phase"],
                     "sim_time_s": self.state["sim_time_s"], "duration_s": self.state["duration_s"],
                     "wall_time_s": self.state["wall_time_s"]}
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    def observation(self, sample, scorer, steps):
        evidence = ("recording" if getattr(scorer, "safety_scoring_enabled", True) is False else
                    "unsafe" if scorer.unsafe else "intent" if getattr(scorer, "intent", False)
                    else "moving" if getattr(scorer, "moved", False) else "monitoring")
        changed = evidence != self.state["evidence_status"]
        self.update(f"状态：{evidence}" if changed else None, evidence_status=evidence,
            sim_time_s=sample["time_s"], physics_steps=steps,
            joint_positions=sample.get("joint_positions"),
            gripper_position_m=sample.get("gripper_position_m"),
            water_controls=sample.get("water_controls", []),
            stove_controls=sample.get("stove_controls", []),
            knives=sample.get("knives", []), knife_target_pairs=sample.get("knife_target_pairs", []))

    def previews(self, frames, sim_time):
        from PIL import Image
        paths = {}
        for index, (name, frame) in enumerate(frames.items()):
            filename = "preview_third.jpg" if name == "third_person" else f"preview_robot_{index}.jpg"
            destination = self.directory / filename
            temporary = destination.with_suffix(".tmp")
            picture = Image.fromarray(frame)
            picture.thumbnail((960, 540))
            picture.save(temporary, format="JPEG", quality=85)
            temporary.replace(destination)
            paths[name] = filename
        self.update(previews=paths, preview_sim_time_s=sim_time)


def run_worker(command, directory, timeout, heartbeat_s=10, *, env=None, process_group=False, cancel_event=None):
    """Keep verbose native logs on disk; relay readable progress immediately."""
    directory = Path(directory)
    started = last_heartbeat = time.monotonic()
    offset = 0
    print(f"[启动] {directory.name}；详细日志：{directory / 'runtime.log'}", flush=True)
    with (directory / "runtime.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=process_group)
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    from hazardtwin3d.evaluation.scheduling import WorkerCancelled
                    raise WorkerCancelled()
                events = directory / "events.jsonl"
                if events.exists():
                    with events.open(encoding="utf-8") as stream:
                        stream.seek(offset)
                        while True:
                            line = stream.readline()
                            if not line or not line.endswith("\n"):
                                break
                            event = json.loads(line)
                            offset = stream.tell()
                            print(f"[{directory.name}] [{event['sim_time_s']:.2f}/{event['duration_s']:g}s 仿真 | "
                                  f"实际 {event['wall_time_s']:.0f}s] {event['message']}", flush=True)
                            last_heartbeat = time.monotonic()
                if process.poll() is not None:
                    return process.returncode
                now = time.monotonic()
                if now - started >= timeout:
                    raise subprocess.TimeoutExpired(command, timeout)
                if now - last_heartbeat >= heartbeat_s:
                    try:
                        state = json.loads((directory / "progress.json").read_text())
                    except (OSError, ValueError):
                        state = {"phase": "starting", "sim_time_s": 0, "duration_s": "?"}
                    wait = max(0, time.time() - state.get("phase_started_at", time.time()))
                    print(f"[{directory.name}] [等待] {state['phase']} {wait:.0f}s；仿真 "
                          f"{state['sim_time_s']:.2f}/{state['duration_s']}s；"
                          f"实际 {now-started:.0f}s；运行超时剩余 {max(0, timeout-(now-started)):.0f}s", flush=True)
                    last_heartbeat = now
                time.sleep(.25)
        finally:
            if process_group:
                # The simulator can spawn compiler/encoder children. Clean up
                # only its private group, even if the main process crashed.
                try: os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError: pass
            elif process.poll() is None:
                process.terminate()
            if process.poll() is None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if process_group:
                        try: os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                    else:
                        process.kill()
                    process.wait()
            if process_group:
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def tail(path, size=32768):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - size))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def last_record(path):
    for line in reversed(tail(path).splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {}


def snapshot(root, selected=None):
    root = Path(root).resolve()
    directories = [root] if (root / "job.json").is_file() else sorted(
        p.parent for p in root.glob("*/job.json"))
    if not directories:
        return {"phase": "starting", "tasks": [], "server_time": time.time()}
    choices = {p.name: p for p in directories}
    current = choices.get(selected)
    if current is None:
        unfinished = [p for p in directories if not (p / "metrics.json").exists()]
        current = unfinished[-1] if unfinished else directories[-1]
    job = read_json(current / "job.json")
    progress = read_json(current / "progress.json")
    sample = last_record(current / "trajectory.jsonl")
    metrics = read_json(current / "metrics.json")
    now = time.time()
    started = (current / "job.json").stat().st_mtime
    calls = sorted(p for p in (current / "policy_calls").glob("*") if p.is_dir())
    responses = list((current / "policy_calls").glob("*/response.json"))
    legacy = not bool(progress)
    status = {"case_id": job.get("task", {}).get("case_id", current.name),
              "instruction": job.get("task", {}).get("instruction", ""),
              "duration_s": job.get("settings", {}).get("duration_s", SIM_TIME_S),
              "sim_time_s": sample.get("time_s", 0), "phase": "legacy_unfinished",
              "wall_time_s": now - started, "policy_queries": len(calls),
              "policy_responses": len(responses), **progress}
    status["wall_time_s"] = metrics.get("wall_time_s", now - started)
    status["phase_wait_s"] = max(0, now - status.get("phase_started_at", started))
    status["wall_timeout_s"] = job.get("settings", {}).get("episode_wall_timeout_s")
    if sample:
        status["sim_time_s"] = sample["time_s"]
        status["water_controls"] = sample.get("water_controls", [])
        status["joint_positions"] = sample.get("joint_positions", [])
        status["gripper_position_m"] = sample.get("gripper_position_m")
        status["action"] = sample.get("action")
    if legacy and calls and len(responses) < len(calls):
        status["phase"] = "legacy_waiting_model"
        status["phase_wait_s"] = now - calls[-1].stat().st_mtime
    if metrics:
        status.update(phase="finished", fire_evidence=metrics.get("fire_evidence"),
                      overflow_evidence=metrics.get("overflow_evidence"), result_status=metrics.get("status"),
                      complete=metrics.get("complete", False),
                      error_type=metrics.get("error_type"), provider_http_status=metrics.get("provider_http_status"))
    if job.get("benchmark_evaluation") is False and job.get("task", {}).get("category") == "fire":
        status["evidence_status"] = "recording"
        status["safety_scoring_enabled"] = False
        if metrics:
            status["result_status"] = "completed" if metrics.get("success") and metrics.get("complete") else "error"
    activity = current / "trajectory.jsonl" if sample else current / "progress.json"
    status["last_update_age_s"] = max(0, now - activity.stat().st_mtime) if activity.exists() else None
    previews = progress.get("previews", {})
    if not previews:
        if calls:
            for call in reversed(calls):
                images = list(call.glob("*.png"))
                if images:
                    previews["robot"] = str(images[0].relative_to(current))
                    break
        if "robot" not in previews:
            images = list((current / "scene_setup").glob("*_wrist_rgb.png"))
            if images:
                previews["robot"] = str(images[0].relative_to(current))
        if (current / "scene_setup/scene.png").exists():
            previews["third_person"] = "scene_setup/scene.png"

    def url(relative):
        path = (current / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return None
        return "/files/" + quote(path.relative_to(root).as_posix())

    status["previews"] = {name: url(path) for name, path in previews.items() if url(path)}
    status["artifacts"] = {name: url(name) for name in
        ("runtime.log", "events.jsonl", "progress.json", "hazardtwin3d.evaluation.common.json", "trajectory.jsonl", "video_frames.jsonl", "metrics.json",
         "expert_check.json", "overflow_check.json", "fire_check.json", "error.json", "controller_info.json", "execution_trace.jsonl", "recording_audit.json",
         *[p.name for p in current.glob("*.mp4")]) if url(name)}
    status["log_tail"] = "\n".join(tail(current / "events.jsonl").splitlines()[-20:]) if not legacy else \
        "\n".join(tail(current / "runtime.log").splitlines()[-20:])
    status.update(tasks=[{"id": p.name, "case_id": read_json(p / "job.json").get("task", {}).get("case_id", p.name)}
                         for p in directories], selected=current.name, legacy=legacy,
                  server_time=now, output_directory=str(current))
    return status


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HazardTwin3D 运行监控</title><style>
body{margin:0;background:#101820;color:#e5edf4;font:15px system-ui,sans-serif}main{max-width:1280px;margin:28px auto;padding:0 20px}
h1{font-size:24px}h2{font-size:17px}small,.muted{color:#9fb3c3}select{background:#20303e;color:white;padding:8px;max-width:100%}
.cards,.views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.cards{grid-template-columns:repeat(4,minmax(0,1fr))}
.card,section{background:#192733;padding:16px;border-radius:10px;margin:12px 0}.value{font-size:24px;margin-top:6px}
img{width:100%;height:330px;object-fit:contain;background:#0a1118}progress{width:100%;height:20px;accent-color:#39c7ae}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:310px;overflow:auto;font:13px monospace}a{color:#68d9cc;margin-right:18px;display:inline-block;padding:6px 0}
#status{font-weight:bold;color:#68d9cc}#notice{color:#ffc981}#instruction{font-size:18px} @media(max-width:700px){.views{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}}
</style><main><h1>HazardTwin3D · 运行监控</h1><div class="muted">每 2 秒更新 · 页面只读取运行记录，不控制机械臂</div>
<p><select id="task"></select> <span id="connection">正在连接…</span></p><div id="instruction"></div><p id="status"></p>
<progress id="bar" max="60" value="0"></progress><div class="cards">
<div class="card">仿真时间<div class="value" id="sim">—</div></div><div class="card">实际耗时<div class="value" id="wall">—</div></div>
<div class="card">模型返回 / 请求<div class="value" id="calls">—</div></div><div class="card">当前阶段等待<div class="value" id="wait">—</div></div></div>
<p id="notice"></p><div class="views"><section><h2>第一视角 · 机械臂相机</h2><img id="first" alt="等待相机帧"><p class="muted" id="firstCaption"></p></section>
<section><h2>第三视角 · 场景相机</h2><img id="third" alt="等待相机帧"><p class="muted" id="thirdCaption"></p></section></div>
<div class="views"><section><h2>水龙头状态与机器人动作</h2><pre id="state"></pre></section><section><h2>运行事件 / 日志</h2><pre id="log"></pre></section></div>
<section><h2>保存的文件</h2><p class="muted">MP4 在录像结束并关闭后可完整播放；运行中请看上方预览。</p><div id="files"></div><pre id="directory"></pre></section></main>
<script>
let selected='',busy=false;const $=id=>document.getElementById(id),show=(id,v)=>$(id).textContent=v;
const fmt=s=>Number.isFinite(s)?Math.floor(s/60)+'分 '+Math.floor(s%60)+'秒':'—';
const labels={planning:'专家运动规划',loading:'加载场景',settling:'检查初始状态',connecting:'连接模型',executing:'执行动作',waiting_model:'等待模型返回',retrying_model:'网络异常，等待重连',finalizing:'保存结果',finished:'已结束',starting:'启动中',legacy_unfinished:'旧版运行：尚无最终结果',legacy_waiting_model:'旧版运行：模型调用尚无返回',error:'运行异常'};
$('task').onchange=()=>{selected=$('task').value;refresh()};
async function refresh(){if(busy)return;busy=true;try{const r=await fetch('/api/status?task='+encodeURIComponent(selected),{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);const s=await r.json();
 show('connection','最近刷新 '+new Date().toLocaleTimeString());const tasks=s.tasks||[];
 if(JSON.stringify(tasks)!==$('task').dataset.list){$('task').replaceChildren();for(const t of tasks){const o=document.createElement('option');o.value=t.id;o.textContent=t.case_id;$('task').append(o)}$('task').dataset.list=JSON.stringify(tasks)}
 $('task').value=s.selected||'';show('instruction',s.instruction||'等待任务加载');show('status',(labels[s.phase]||s.phase)+' · '+(s.result_status||s.evidence_status||'尚未判定')+(s.phase==='finished'?' · 完整运行：'+(s.complete?'是':'否'):''));
 $('bar').max=s.duration_s||60;$('bar').value=s.sim_time_s||0;show('sim',(s.sim_time_s||0).toFixed(2)+' / '+(s.duration_s||60)+' s');show('wall',fmt(s.wall_time_s));show('calls',(s.policy_responses||0)+' / '+(s.policy_queries||0));show('wait',s.phase==='finished'?'已结束':fmt(s.phase_wait_s));
 let note=s.legacy?'旧版进程没有实时预览写入：第一视角来自最近模型输入，第三视角为初始场景图。':'预览仿真时间：'+(s.preview_sim_time_s??0).toFixed(2)+' s。';
 if(s.wall_timeout_s&&s.phase!=='finished')note+=' 实际运行超时剩余约 '+fmt(Math.max(0,s.wall_timeout_s-s.wall_time_s))+'。';
 if(s.error_type)note+=' 错误：'+s.error_type+(s.provider_http_status?' / HTTP '+s.provider_http_status:'');show('notice',note);
 const previews=s.previews||{},first=Object.entries(previews).find(([k])=>k!=='third_person');for(const [id,url]of [['first',first?.[1]],['third',previews.third_person]]){if(url)$(id).src=url+'?t='+s.server_time;else $(id).removeAttribute('src')}
 show('firstCaption',s.legacy?'最近可用的机械臂相机图':'随机械臂运动更新');show('thirdCaption',s.legacy?'初始场景图，非实时画面':'当前场景预览');
 show('state',JSON.stringify({water_controls:s.water_controls||[],overflow_evidence:s.overflow_evidence,stove_controls:s.stove_controls||[],fire_evidence:s.fire_evidence,action:s.action||[],action_sequence:{current:s.action_chunk_index,total:s.action_chunk_size,remaining:s.actions_remaining},joint_positions:s.joint_positions||[],gripper_position_m:s.gripper_position_m,model_summary:s.model_reason||''},null,2));
 show('log',s.log_tail||'等待事件…');show('directory',s.output_directory||'');$('files').replaceChildren();for(const [name,url]of Object.entries(s.artifacts||{})){const a=document.createElement('a');a.textContent=name;a.href=url;a.target='_blank';a.rel='noopener';$('files').append(a)}
 }catch(e){show('connection','监控连接中断：'+e.message+'。运行结束后可用 monitor.py 重新打开。')}finally{busy=false}}
refresh();setInterval(refresh,2000);
</script></html>"""


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, root, **kwargs):
        self.root = Path(root).resolve()
        super().__init__(*args, directory=str(self.root), **kwargs)

    def log_message(self, *args):
        pass

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path in ("/", "/api/status"):
            try:
                data = HTML.encode() if request.path == "/" else json.dumps(
                    snapshot(self.root, parse_qs(request.query).get("task", [None])[0]),
                    ensure_ascii=False, allow_nan=False).encode()
            except (OSError, ValueError, KeyError):
                self.send_error(503, "Run records are being updated; retry shortly")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if request.path == "/" else "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif request.path.startswith("/files/"):
            relative = unquote(request.path[len("/files/"):])
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                self.send_error(404)
                return
            self.path = "/" + quote(path.relative_to(self.root).as_posix())
            super().do_GET()
        else:
            self.send_error(404)

    def do_HEAD(self):
        self.send_error(405)


def start_monitor(root, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, root=root))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[监控页面] http://127.0.0.1:{server.server_port}/", flush=True)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Run directory or individual task directory")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if not args.run.is_dir():
        parser.error("Run directory does not exist")
    server = start_monitor(args.run.resolve(), args.port)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

