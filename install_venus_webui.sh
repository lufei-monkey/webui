#!/usr/bin/env bash
# Realtime-Venus independent Web UI; does not modify ComfyUI or install packages.
set -euo pipefail
umask 077
DEST="${VENUS_WEBUI_DIR:-/opt/realtime-venus/webui}"
mkdir -p "$DEST"
cd "$DEST"
for f in server.py index.html capture.js start.sh; do
  if [[ -e "$f" ]]; then
    echo "Refusing to overwrite $DEST/$f. Move the existing directory aside or choose VENUS_WEBUI_DIR."
    exit 1
  fi
done
cat > server.py <<'VENUS_FILE_SERVER_PY'
import asyncio
import base64
import hmac
import json
import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
API = os.getenv("VENUS_MODEL_API", "http://127.0.0.1:8031").rstrip("/")
MODEL = os.getenv("VENUS_MODEL_DIR", "/opt/realtime-venus/models/Realtime-Venus-Omni-heretic-ARA")
TOKEN = os.environ.get("VENUS_UI_TOKEN", "")
if len(TOKEN) < 16:
    raise RuntimeError("VENUS_UI_TOKEN must contain at least 16 characters")

app = FastAPI(title="Venus Local Voice", docs_url=None, redoc_url=None)
slot = asyncio.Lock()
tokenizer = None
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
except Exception as e:
    print("Optional subtitle tokenizer unavailable:", e, flush=True)


@app.get("/")
async def index():
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/capture.js")
async def worklet():
    return FileResponse(ROOT / "capture.js", media_type="application/javascript")


@app.get("/health")
async def health():
    async with httpx.AsyncClient(timeout=3) as client:
        try:
            r = await client.get(API + "/healthz")
            ready = r.is_success and bool(r.json().get("ready"))
        except Exception:
            ready = False
    return {"ui": True, "model_ready": ready, "busy": slot.locked(), "subtitles": tokenizer is not None}


@app.websocket("/ws")
async def websocket(ws: WebSocket):
    origin = ws.headers.get("origin")
    if origin and urlsplit(origin).netloc.lower() != ws.headers.get("host", "").lower():
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        auth = await asyncio.wait_for(ws.receive_json(), 10)
        if not isinstance(auth, dict) or auth.get("type") != "auth" or not hmac.compare_digest(str(auth.get("token", "")), TOKEN):
            await ws.send_json({"type": "error", "message": "访问令牌不正确"})
            await ws.close(code=1008)
            return
    except Exception:
        await ws.close(code=1008)
        return
    if slot.locked():
        await ws.send_json({"type": "error", "message": "已有活动会话，请先结束后再连接"})
        await ws.close(code=1013)
        return
    async with slot:
        sid = uuid.uuid4().hex
        inc = None
        tasks = []
        async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=5)) as client:
            async def post(path, body=None, params=None):
                r = await client.post(API + path, json=body, params=params)
                if not r.is_success:
                    raise RuntimeError(f"模型接口 {r.status_code}: {r.text[:500]}")
                return r.json()
            try:
                opened = await post("/sessions", {"session_id": sid, "model": "Realtime-Venus-Omni", "length_penalty": 1.0})
                inc = opened["incarnation"]
                special = opened.get("capabilities", {}).get("special_token_ids", {})
                control = set(special.values())
                common = {"session_id": sid, "incarnation": inc}
                seq = 0
                await ws.send_json({"type": "ready", "session_id": sid, "subtitles": tokenizer is not None})

                async def ingest():
                    nonlocal seq
                    while True:
                        msg = await ws.receive()
                        if msg["type"] == "websocket.disconnect":
                            return
                        pcm = msg.get("bytes")
                        if pcm is not None:
                            if not pcm or len(pcm) > 32000 or len(pcm) % 2:
                                raise ValueError("音频必须为16kHz单声道PCM16，每包不超过1秒")
                            seq += 1
                            await post(f"/sessions/{sid}/audio", {**common, "event_seq": seq, "sample_rate_hz": 16000, "channels": 1, "data": base64.b64encode(pcm).decode()})
                            continue
                        data = json.loads(msg.get("text") or "{}")
                        kind = data.get("type")
                        if kind == "stop":
                            return
                        if kind == "frame":
                            frame = data.get("data", "")
                            if not isinstance(frame, str) or len(frame) > 300000:
                                raise ValueError("图像大小超限")
                            base64.b64decode(frame, validate=True)
                            seq += 1
                            await post(f"/sessions/{sid}/video_frame", {**common, "event_seq": seq, "mime_type": "image/jpeg", "data": frame})
                        elif kind == "ack":
                            await post(f"/sessions/{sid}/playback_ack", {**common, "utterance_id": str(data["generation_id"]), "cumulative_played_chunks": int(data["audio_chunk_seq"])})

                async def output():
                    generation = None
                    visible = []
                    private = False
                    while True:
                        r = await client.post(API + f"/sessions/{sid}/output", params={"incarnation": inc, "timeout_s": 10})
                        if r.status_code == 408:
                            continue
                        if not r.is_success:
                            raise RuntimeError(f"输出错误 {r.status_code}: {r.text[:500]}")
                        result = r.json()
                        gen = result.get("generation_id")
                        if gen != generation:
                            generation = gen
                            visible = []
                            private = False
                        ids = result.get("total_token_ids", [])
                        for tid in ids:
                            if tid in (special.get("<delegate>"), special.get("<backend>")):
                                private = True
                            elif tid in (special.get("</delegate>"), special.get("</backend>")):
                                private = False
                            elif tid not in control and not private:
                                visible.append(tid)
                        caption = tokenizer.decode(visible, skip_special_tokens=True) if tokenizer and visible else ""
                        # 未实现外部任务执行；不播放含委派控制标记的推理分块。
                        audio = result.get("audio")
                        if private or any(t in ids for t in (special.get("<delegate>"), special.get("</delegate>"), special.get("<backend>"), special.get("</backend>")) if t is not None):
                            audio = None
                        await ws.send_json({"type": "output", "generation_id": gen, "text": caption, "audio": audio, "audio_chunk_seq": result.get("audio_chunk_seq"), "finished": result.get("turn_finished", False)})

                tasks = [asyncio.create_task(ingest()), asyncio.create_task(output())]
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    t.result()
            except WebSocketDisconnect:
                pass
            except Exception as e:
                print("Session error:", repr(e), flush=True)
                try:
                    await ws.send_json({"type": "error", "message": str(e)})
                except Exception:
                    pass
            finally:
                for t in tasks:
                    t.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if inc is not None:
                    try:
                        await client.delete(API + f"/sessions/{sid}", params={"incarnation": inc, "reason": "webui_disconnect"})
                    except Exception as e:
                        print("Session cleanup failed:", e, flush=True)
                try:
                    await ws.close()
                except Exception:
                    pass
VENUS_FILE_SERVER_PY
cat > index.html <<'VENUS_FILE_INDEX_HTML'
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Venus Local Voice</title>
<style>
:root{color-scheme:dark;--bg:#11151b;--panel:#1b222c;--border:#303a46;--text:#e7edf3;--muted:#a4b2c0;--accent:#60dfc1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);font:15px/1.6 system-ui,sans-serif;color:var(--text)}main{max-width:980px;margin:auto;padding:32px 20px}header{display:flex;align-items:center;justify-content:space-between;gap:15px;margin-bottom:24px}h1{font-size:25px;margin:0;letter-spacing:.02em}h2{font-size:16px;margin:0 0 16px}.muted{color:var(--muted);font-size:13px}.pill{border:1px solid var(--border);border-radius:20px;padding:5px 12px;color:var(--accent);font-size:13px}.layout{display:grid;grid-template-columns:310px 1fr;gap:18px}.panel{border:1px solid var(--border);background:var(--panel);border-radius:16px;padding:20px}input,button{font:inherit;border-radius:9px;border:1px solid var(--border);padding:10px 13px;background:#111820;color:var(--text)}input{width:100%;margin:6px 0 12px}button{cursor:pointer}button:disabled{opacity:.42;cursor:not-allowed}.primary{background:var(--accent);color:#101c19;font-weight:700;width:100%;border:0}.row{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}.row button{flex:1}.visual{height:180px;display:grid;place-items:center;position:relative;margin-bottom:14px;background:#141b23;border-radius:12px;overflow:hidden}.orb{height:86px;width:86px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#b4ffea,#249c87 50%,#10352e 85%);box-shadow:0 0 40px #37d9b333}.live .orb{animation:pulse 1.6s infinite alternate}@keyframes pulse{to{transform:scale(1.13);box-shadow:0 0 65px #37d9b366}}video{width:100%;height:100%;object-fit:cover;position:absolute;display:none}.chat{height:350px;overflow:auto;display:flex;flex-direction:column;gap:12px}.bubble{background:#25313c;border:1px solid #344553;border-radius:12px;padding:12px 16px;white-space:pre-wrap;overflow-wrap:anywhere}.bubble small{display:block;color:var(--accent);margin-bottom:4px}.status{margin:12px 0 0;min-height:44px;color:var(--muted);overflow-wrap:anywhere}.error{color:#ff9c9c}.footer{margin-top:20px;color:var(--muted);font-size:12px}@media(max-width:700px){.layout{grid-template-columns:1fr}header{align-items:flex-start}}
</style>
</head>
<body><main>
<header><div><h1>Venus Local Voice</h1><div class="muted">本地实时语音与视频对话</div></div><span id="health" class="pill">检查服务中</span></header>
<div class="layout">
<section class="panel">
<h2>会话控制</h2>
<div id="visual" class="visual"><div class="orb"></div><video id="video" autoplay playsinline muted></video></div>
<label for="token" class="muted">服务访问令牌</label><input id="token" type="password" autocomplete="off" placeholder="输入启动时生成的令牌">
<label><input style="width:auto;margin:0 6px 0 0" type="checkbox" id="camera">启用摄像头（约 1 帧/秒）</label>
<div class="row"><button class="primary" id="start">开始对话</button></div>
<div class="row"><button id="interrupt" disabled>停止当前播放</button><button id="stop" disabled>结束会话</button></div>
<div class="status" id="status">请允许麦克风权限，建议使用耳机。</div>
</section>
<section class="panel"><h2>对话字幕</h2><div class="chat" id="chat"><div class="muted" id="empty">开始对话后，模型生成的文本会显示在这里。</div></div><div class="row"><button id="clear">清空字幕</button></div></section>
</div>
<div class="footer">输入：16 kHz PCM · 输出：24 kHz PCM · 单会话 · 无外部任务代理</div>
</main>
<script>
const $ = id => document.getElementById(id);
let ws, ctx, media, capture, source, zero, timer, nextTime=0, playing=new Set(), rows=new Map(), active=false, current=false, stoppedGeneration=null, lastGeneration=null;
function status(text,error=false){$("status").textContent=text;$("status").classList.toggle("error",error)}
async function health(){try{let r=await fetch("/health",{cache:"no-store"});let j=await r.json();$("health").textContent=j.model_ready?(j.busy?"模型在线 · 会话中":"模型在线"):"模型未就绪"}catch{$("health").textContent="服务离线"}}
health();setInterval(health,5000);
function stopPlayback(){for(const item of playing){item.cancelled=true;try{item.node.stop()}catch{}}playing.clear();nextTime=ctx?ctx.currentTime:0;}
function cleanup(message){active=false;current=false;clearInterval(timer);timer=null;if(ws){let old=ws;ws=null;try{if(old.readyState===1)old.send(JSON.stringify({type:"stop"}));old.close()}catch{}}stopPlayback();if(capture)capture.disconnect();if(source)source.disconnect();if(zero)zero.disconnect();if(media)media.getTracks().forEach(t=>t.stop());media=null;capture=null;source=null;zero=null;if(ctx){ctx.close().catch(()=>{});ctx=null}$("video").srcObject=null;$("video").style.display="none";$("visual").classList.remove("live");$("start").disabled=false;$("stop").disabled=true;$("interrupt").disabled=true;$("camera").disabled=false;if(message)status(message);}
function transmit(payload){if(!active||!ws||ws.readyState!==1)return;if(ws.bufferedAmount>524288){cleanup();status("网络积压过大，请重新连接",true);return;}ws.send(payload);}
function frame(){if(!active||!$("video").videoWidth)return;let v=$("video"),c=document.createElement("canvas");c.width=480;c.height=Math.round(480*v.videoHeight/v.videoWidth);c.getContext("2d").drawImage(v,0,0,c.width,c.height);transmit(JSON.stringify({type:"frame",data:c.toDataURL("image/jpeg",.65).split(",")[1]}));}
function play(msg){if(!ctx||!msg.audio?.data||msg.generation_id===stoppedGeneration)return;let a=msg.audio, raw=atob(a.data), buf=new ArrayBuffer(raw.length), bytes=new Uint8Array(buf);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);if(raw.length%2)return;let dv=new DataView(buf), b=ctx.createBuffer(1,raw.length/2,a.sample_rate_hz||24000), samples=b.getChannelData(0);for(let i=0;i<samples.length;i++)samples[i]=dv.getInt16(i*2,true)/32768;
let node=ctx.createBufferSource();node.buffer=b;node.connect(ctx.destination);let item={node,cancelled:false};playing.add(item);let at=Math.max(ctx.currentTime+0.035,nextTime);nextTime=at+b.duration;node.start(at);node.onended=()=>{playing.delete(item);if(!item.cancelled&&msg.audio_chunk_seq!=null)transmit(JSON.stringify({type:"ack",generation_id:msg.generation_id,audio_chunk_seq:msg.audio_chunk_seq}));};}
function subtitle(msg){if(!msg.text)return;let id=msg.generation_id;if(!rows.has(id)){ $("empty")?.remove();let el=document.createElement("div");el.className="bubble";let name=document.createElement("small");name.textContent="Venus";let text=document.createElement("span");el.append(name,text);$("chat").append(el);rows.set(id,text);}rows.get(id).textContent=msg.text;$("chat").scrollTop=$("chat").scrollHeight;}
$("start").onclick=async()=>{if(current)return;if(!window.isSecureContext||!navigator.mediaDevices){status("麦克风需要 HTTPS 或 localhost，请使用 SSH 隧道访问。",true);return;}if(!$("token").value){status("请输入服务访问令牌。",true);return;}current=true;$("start").disabled=true;$("stop").disabled=false;$("camera").disabled=true;stoppedGeneration=null;lastGeneration=null;try{
ctx=new AudioContext();await ctx.resume();await ctx.audioWorklet.addModule("/capture.js");
media=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:$("camera").checked?{width:{ideal:640},height:{ideal:480}}:false});
if(!current){media.getTracks().forEach(t=>t.stop());return;}
if($("camera").checked){$("video").srcObject=media;$("video").style.display="block";}
let socket=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/ws");ws=socket;
socket.onopen=()=>{if(ws===socket)socket.send(JSON.stringify({type:"auth",token:$("token").value}));};
socket.onmessage=e=>{if(ws!==socket)return;try{let msg=JSON.parse(e.data);if(msg.type==="error"){cleanup();status(msg.message,true);return;}if(msg.type==="ready"){active=true;$("visual").classList.add("live");$("interrupt").disabled=false;status(msg.subtitles?"连接成功，可以直接说话。":"连接成功，字幕解码器不可用，语音仍可测试。");source=ctx.createMediaStreamSource(media);capture=new AudioWorkletNode(ctx,"venus-capture");zero=ctx.createGain();zero.gain.value=0;capture.port.onmessage=ev=>transmit(ev.data);source.connect(capture).connect(zero).connect(ctx.destination);if($("camera").checked)timer=setInterval(frame,1000);}else if(msg.type==="output"){lastGeneration=msg.generation_id;subtitle(msg);play(msg);}}catch(err){cleanup();status(String(err),true);}};
socket.onerror=()=>{if(ws===socket){cleanup();status("WebSocket 连接失败",true);}};
socket.onclose=()=>{if(ws===socket)cleanup("会话已断开");};
}catch(e){cleanup();status(String(e),true);}};
$("stop").onclick=()=>cleanup("会话已结束");
$("interrupt").onclick=()=>{stoppedGeneration=lastGeneration;stopPlayback();status("已停止当前回复的本地播放；模型仍保持监听。");};
$("clear").onclick=()=>{$("chat").replaceChildren();rows.clear();};
window.addEventListener("pagehide",()=>cleanup());
</script></body></html>
VENUS_FILE_INDEX_HTML
cat > capture.js <<'VENUS_FILE_CAPTURE_JS'
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.phase = 0;
    this.sum = 0;
    this.weight = 0;
    this.packet = new ArrayBuffer(6400);
    this.view = new DataView(this.packet);
    this.pos = 0;
  }
  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    // Weighted box resampler, retaining phase across worklet blocks.
    for (const s of samples) {
      let left = 1;
      while (left > 1e-9) {
        const take = Math.min(left, this.ratio - this.phase);
        this.sum += s * take;
        this.weight += take;
        this.phase += take;
        left -= take;
        if (this.phase >= this.ratio - 1e-9) {
          const v = Math.max(-1, Math.min(1, this.sum / this.weight));
          this.view.setInt16(this.pos * 2, v < 0 ? v * 32768 : v * 32767, true);
          this.pos++;
          this.phase = this.sum = this.weight = 0;
          if (this.pos === 3200) {
            this.port.postMessage(this.packet, [this.packet]);
            this.packet = new ArrayBuffer(6400);
            this.view = new DataView(this.packet);
            this.pos = 0;
          }
        }
      }
    }
    return true;
  }
}
registerProcessor("venus-capture", Capture);
VENUS_FILE_CAPTURE_JS
cat > start.sh <<'VENUS_FILE_START_SH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export VENUS_UI_TOKEN="$(cat .token)"
export VENUS_MODEL_API="${VENUS_MODEL_API:-http://127.0.0.1:8031}"
exec /opt/realtime-venus/venv/bin/python -m uvicorn server:app --host "${VENUS_UI_HOST:-0.0.0.0}" --port "${VENUS_UI_PORT:-8032}" --workers 1 --ws-max-size 524288
VENUS_FILE_START_SH
chmod 700 start.sh
if [[ ! -s .token ]]; then
  python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > .token
fi
chmod 600 .token
echo "Installed: $DEST"
echo "Start model API first, then: bash $DEST/start.sh"
echo "Read access token privately: cat $DEST/.token"
