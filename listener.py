"""Local, opt-in ASMR listener feedback. No external requests or account."""
import json
import math
import re
import secrets
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

EVENTS={"play","pause","seek","heartbeat","ended","tingle","state_on","state_off","rating"}
def record_event(path,info,session,event):
    kind=event.get("event")
    pos=event.get("position")
    if kind not in EVENTS or isinstance(pos,bool) or not isinstance(pos,(float,int)) or not math.isfinite(pos) or not 0<=pos<=info["seconds"]+.1:
        raise ValueError("Invalid event or playback position")
    score=event.get("score")
    if kind in ("tingle","rating"):
        if type(score) is not int or score not in ((1,2,3) if kind=="tingle" else (-1,0,1,2,3)):
            raise ValueError("Invalid rating")
    else: score=None
    playing=event.get("playing")
    if type(playing) is not bool: raise ValueError("Missing playing state")
    # Server time and media time kept separately; no negative labels inferred.
    row=dict(session=session,event=kind,position=min(pos,info["seconds"]),score=score,playing=playing,
             created=time.time(),latent_frame=int(min(pos,info["seconds"])*info["sample_rate"]/info["hop"]),
             seed=info.get("seed"),codec_hash=info.get("codec_hash"),checkpoint=info.get("checkpoint"),
             latent_file=info.get("latent_file"))
    with path.open("a") as f: f.write(json.dumps(row,allow_nan=False)+"\n")
    return row

HTML="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ASMR listening session</title><style>
body{color:#ddd;background:#17191d;font:16px system-ui;max-width:640px;margin:12vh auto;padding:18px}
audio{width:100%;margin:20px 0}button{font:inherit;color:inherit;background:#30343c;border:1px solid #666;border-radius:8px;padding:12px;margin:5px;cursor:pointer}button.active{background:#315f50}small{color:#aab}#status{min-height:2em}h2{font-size:19px}
</style><h1>ASMR listening session</h1><p id="name"></p><audio id="audio" controls preload="metadata" src="/audio"></audio>
<h2>Tingle intensity</h2><button data-score="1">1 Mild</button><button data-score="2">2 Medium</button><button data-score="3">3 Strong</button>
<h2>Receptive state</h2><button id="state">Mark state onset</button>
<p><small>Keyboard: 1–3 = tingle intensity; R = receptive state on/off. A tingle does not automatically change state. Mark only what you experience.</small></p>
<h2>Optional local rating</h2><button id="bad">−1 Unpleasant</button><button id="neutral">0 Neutral</button><button id="good">+1 Pleasant</button><p id="status"></p>
<small>Playback, pauses, seeks and 5-second exposure samples are logged locally. Unmarked intervals are not negative ratings.</small>
<script>
const token=TOKEN, a=document.querySelector('#audio'), status=document.querySelector('#status');
let state=false;
document.querySelector('#name').textContent=NAME;
let pending=Promise.resolve();
function send(event,score=null){
 const body=JSON.stringify({event,position:a.currentTime,playing:!a.paused&&!a.ended,score});
 pending=pending.catch(()=>{}).then(async()=>{const r=await fetch('/event',{method:'POST',headers:{'Content-Type':'application/json','X-Session-Token':token},body});if(!r.ok)throw Error('log rejected');if(event!=='heartbeat')status.textContent='Logged '+event+' @ '+JSON.parse(body).position.toFixed(1)+'s';}).catch(e=>{status.textContent='Logging failed: '+e.message;});
}
function toggle(){state=!state;send(state?'state_on':'state_off');let b=document.querySelector('#state');b.textContent=state?'Mark state loss':'Mark state onset';b.classList.toggle('active',state)}
document.querySelector('#state').onclick=toggle;
document.querySelectorAll('[data-score]').forEach(b=>b.onclick=()=>send('tingle',Number(b.dataset.score)));
for(const [id,score] of [['bad',-1],['neutral',0],['good',1]])document.getElementById(id).onclick=()=>send('rating',score);
for(const [event,kind] of [['play','play'],['pause','pause'],['seeked','seek'],['ended','ended']])a.addEventListener(event,()=>send(kind));
setInterval(()=>{if(!a.paused&&!a.ended)send('heartbeat')},5000);
document.addEventListener('keydown',e=>{if(e.repeat||e.ctrlKey||e.altKey||e.metaKey)return;if('123'.includes(e.key)&&e.key.length===1){e.preventDefault();send('tingle',Number(e.key))}else if(e.key.toLowerCase()==='r'){e.preventDefault();toggle()}});
</script></html>"""

def listen(a):
    audio=Path(a.audio).resolve()
    info=json.loads(audio.with_suffix(".json").read_text())
    if not audio.is_file(): raise ValueError("Missing generated audio")
    session=uuid.uuid4().hex
    token=secrets.token_urlsafe(24)
    log=audio.with_suffix(".sessions.jsonl")
    html=HTML.replace("TOKEN",json.dumps(token)).replace("NAME",json.dumps(audio.name).replace("<","\\u003c")).encode()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=="/":
                self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8")
                self.send_header("Content-Length",str(len(html)));self.end_headers();self.wfile.write(html);return
            if path!="/audio": self.send_error(404);return
            size=audio.stat().st_size;start=0;end=size-1;partial=False
            header=self.headers.get("Range")
            if header:
                m=re.fullmatch(r"bytes=(\d*)-(\d*)",header)
                if not m or not any(m.groups()): self.send_error(416);return
                lo,hi=m.groups()
                if lo: start=int(lo);end=min(end,int(hi)) if hi else end
                else: start=max(0,size-int(hi))
                if not 0<=start<=end<size: self.send_error(416);return
                partial=True
            self.send_response(206 if partial else 200)
            self.send_header("Content-Type","audio/wav");self.send_header("Accept-Ranges","bytes")
            self.send_header("Content-Length",str(end-start+1))
            if partial:self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with audio.open("rb") as f:
                    f.seek(start);remaining=end-start+1
                    while remaining:
                        data=f.read(min(65536,remaining))
                        if not data: break
                        self.wfile.write(data);remaining-=len(data)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_POST(self):
            if urlsplit(self.path).path!="/event" or self.headers.get("X-Session-Token")!=token:
                self.send_error(403);return
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=4096:raise ValueError("Bad request size")
                record_event(log,info,session,json.loads(self.rfile.read(n)))
            except (ValueError,TypeError,AttributeError,KeyError):
                self.send_error(400);return
            self.send_response(204);self.end_headers()
        def log_message(self,*args):pass
    with ThreadingHTTPServer(("127.0.0.1",a.port),Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port} | logging to {log} | Ctrl-C to stop",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
