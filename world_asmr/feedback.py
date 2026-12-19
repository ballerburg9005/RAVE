"""Local, opt-in listener buttons and conservative plan-only preference model."""
import argparse
import json
import math
import mimetypes
import re
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .data import EVENT,sha


def features(plan, seconds):
    """Delayed history: summarize 0–10, 10–30 and 30–60 s before mark."""
    t=max(1,min(len(plan),math.floor(seconds/EVENT)))
    vals=[]
    for near,far in ((0,10),(10,30),(30,60)):
        a=max(0,t-math.ceil(far/EVENT));b=max(0,t-math.floor(near/EVENT))
        x=plan[a:b]
        if not len(x): x=plan[:1]
        vals.extend((x.mean(0),x.std(0)))
    return np.concatenate(vals).astype(np.float64)


def group_weights(y,groups=None):
    if groups is None: groups=np.arange(len(y))
    groups=np.asarray(groups)
    w=np.zeros(len(y),np.float64)
    for label in (0,1):
        subset=y==label
        unique=np.unique(groups[subset])
        for key in unique:
            mask=subset & (groups==key)
            w[mask]=.5/(len(unique)*mask.sum())
    return w


def logistic(x,y,groups=None):
    mean=x.mean(0);std=np.maximum(x.std(0),.1)
    z=np.clip((x-mean)/std,-4,4)
    balanced=group_weights(y,groups)
    def f(w):
        logits=z@w[:-1]+w[-1]
        loss=(balanced*(np.logaddexp(0,logits)-y*logits)).sum()+.1*(w[:-1]**2).sum()
        grad=balanced*(expit(logits)-y)
        return loss,np.r_[z.T@grad+.2*w[:-1],grad.sum()]
    result=minimize(f,np.zeros(z.shape[1]+1),jac=True,method="L-BFGS-B")
    if not result.success: raise ValueError("Reward optimization did not converge")
    return mean,std,result.x


def probs(x,model):
    mean,std,w=model
    return expit(np.clip((x-mean)/std,-4,4)@w[:-1]+w[-1])


def auc(y,p,groups=None):
    # Group-balanced, weighted pairwise AUC. Equal-class/session weighting
    # prevents a very long marked session from dominating the validation.
    pos=p[y==1];neg=p[y==0]
    if not len(pos) or not len(neg): raise ValueError("AUC requires both explicit labels")
    w=group_weights(y,groups)
    wp=w[y==1]/w[y==1].sum();wn=w[y==0]/w[y==0].sum()
    # Bound temporary memory when feedback logs become large.
    score=0.
    for a in range(0,len(pos),128):
        p=pos[a:a+128,None];weight=wp[a:a+128,None]*wn[None,:]
        score+=float((weight*((p>neg[None,:])+.5*(p==neg[None,:]))).sum())
    return score


def fit(logs,out):
    by={}
    generated_groups=set()
    dataset=None
    for path in sorted(Path(logs).glob("*.jsonl")):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r["label"] not in ("tingle","no_effect") or r["seconds"]<60: continue
            if r.get("receptive")=="not_receptive": continue
            if dataset is None: dataset=r["dataset"]
            if r["dataset"]!=dataset: raise ValueError("Do not mix dataset versions")
            # Group by actual generated audio hash, not by page refresh.
            key=r.get("anchor_group") or r.get("anchor_source") or r["audio_sha"]
            if r.get("kind","generated")=="generated": generated_groups.add(key)
            rows=by.setdefault(key,[])
            if any(x[3]==r["audio_sha"] and abs(x[0]-r["seconds"])<15 for x in rows): continue
            path2=Path(r["plan"])
            if sha(path2)!=r["plan_sha"]: raise ValueError("Feedback plan changed")
            plan=np.load(path2)
            rows.append((r["seconds"],features(plan,r["seconds"]),int(r["label"]=="tingle"),r["audio_sha"],r.get("kind","generated")))
    if len(by)<4: raise ValueError("Need explicit responses across >=4 independent source-outline or unconditional-session groups")
    if len(generated_groups)<2: raise ValueError("Need at least two independent generated-session groups, even if reference marks are available")
    groups=list(by)
    x=np.stack([r[1] for k in groups for r in by[k]])
    y=np.array([r[2] for k in groups for r in by[k]])
    g=np.array([i for i,k in enumerate(groups) for r in by[k]])
    generated=np.array([r[4]=="generated" for k in groups for r in by[k]])
    if min(sum(y==0),sum(y==1))<12: raise ValueError("Need >=12 separated explicit marks of each type")
    pred=np.zeros(len(y))
    for i in range(len(groups)):
        mask=g!=i
        if len(np.unique(y[mask]))!=2: raise ValueError("Both labels must occur across multiple sessions")
        pred[~mask]=probs(x[~mask],logistic(x[mask],y[mask],g[mask]))
    quality=auc(y,pred,g)
    gy=y[generated]
    if len(np.unique(gy))!=2: raise ValueError("Generated examples must contain both labels")
    if any(len(np.unique(g[generated & (y==v)]))<2 for v in (0,1)):
        raise ValueError("Each generated label must occur in at least two independent source groups")
    gquality=auc(gy,pred[generated],g[generated])
    print("Leave-one-source-group-out AUC:",quality,"; generated-only heldout AUC:",gquality)
    if min(quality,gquality)<.60: raise ValueError("Reward did not beat conservative validation gate; collect more feedback")
    mean,std,w=logistic(x,y,g)
    out=Path(out)
    if out.suffix!=".npz" or out.exists(): raise ValueError("Use a new .npz reward filename")
    np.savez(out,mean=mean,std=std,w=w,dataset=np.array(dataset),cv_auc=quality,generated_cv_auc=gquality,labels=len(y))
    print("Wrote reward; it ranks plans, never changes codec weights")


def load_reward(path,dataset):
    d=dict(np.load(path,allow_pickle=False))
    if str(d["dataset"])!=dataset or min(float(d["cv_auc"]),float(d["generated_cv_auc"]))<.60:
        raise ValueError("Incompatible/unvalidated reward")
    return d["mean"],d["std"],d["w"]


def score_plan(plan,model):
    if len(plan)*EVENT<60: raise ValueError("Reward needs at least 60 seconds of planned context")
    times=np.arange(60,len(plan)*EVENT+1,10)
    x=np.stack([features(plan,t) for t in times])
    z=(x-model[0])/model[1]
    return float(np.clip(probs(x,model).mean()-.15*np.mean(np.abs(z)>3),0,1))


def listen(audio,logs,port,reference=None):
    audio=Path(audio).resolve()
    if reference:
        plan,info=reference
        plan=Path(plan).resolve()
        kind="reference"
    else:
        plan=audio.with_suffix(".plan.npy");meta=audio.with_suffix(".meta.json")
        info=json.loads(meta.read_text())
        if info.get("oracle") or info.get("reconstruct"): raise ValueError("Feedback must be on generated plans or explicit training references")
        kind="generated"
    if not audio.is_file() or not plan.is_file(): raise ValueError("Missing audio/plan")
    logs=Path(logs).resolve();logs.mkdir(parents=True,exist_ok=True)
    session=secrets.token_hex(16);token=secrets.token_hex(24)
    media_type=mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
    log=logs/f"{session}.jsonl";audio_hash=sha(audio);plan_hash=sha(plan)
    page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ASMR listener</title><style>body{background:#10151d;color:#e8f0f5;font:18px system-ui;max-width:680px;margin:60px auto;padding:20px}audio{width:100%;margin:20px 0}button,select{font:inherit;background:#27384a;color:white;border:1px solid #53677c;border-radius:12px;padding:15px;margin:6px}button:first-of-type{background:#28615a}p{line-height:1.5;color:#b9c8d5}</style>
<h1>ASMR listener</h1><p>Listen normally. Mark an actual experience, not every second. Missing marks aren't negatives.</p>
<audio id=a controls preload=metadata src="/audio"></audio>
<label>Receptive right now? <select id=r><option value=unknown>Not sure</option><option value=receptive>Yes</option><option value=not_receptive>No</option></select></label>
<div><button onclick="mark('tingle')">Actual tingle</button><button onclick="mark('no_effect')">Explicitly no effect</button></div><p id=status aria-live=polite></p><p>Marks use the preceding minute of the plan. Only explicit marks are recorded locally.</p>
<script>const a=document.querySelector('#a'),r=document.querySelector('#r'),s=document.querySelector('#status');let heard=0,last=0;a.addEventListener('seeking',()=>{heard=0;last=a.currentTime});a.addEventListener('ratechange',()=>{heard=0;last=a.currentTime});a.addEventListener('timeupdate',()=>{const d=a.currentTime-last;if(!a.paused&&!a.seeking&&a.playbackRate===1&&d>=0&&d<1.5)heard+=d;else if(d<0||d>=1.5)heard=0;last=a.currentTime});async function mark(label){if(heard<60||a.currentTime<60){s.textContent='Listen continuously for a minute first (seeking resets the interval).';return}if(a.paused||a.playbackRate!==1){s.textContent='Resume normal-speed listening before marking.';return}try{const v=await fetch('/mark',{method:'POST',headers:{'Content-Type':'application/json','X-Session-Token':'TOKEN'},body:JSON.stringify({label,seconds:a.currentTime,receptive:r.value,heard,rate:a.playbackRate})});s.textContent=v.ok?'Saved locally.':'Not saved.'}catch(e){s.textContent='Failed to save.'}}</script>""".replace("TOKEN",token)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=="/":
                b=page.encode();self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Content-Length",str(len(b)));self.end_headers();self.wfile.write(b);return
            if self.path!="/audio": self.send_error(404);return
            size=audio.stat().st_size
            start,end=0,size-1
            range_=self.headers.get("Range")
            if range_:
                m=re.fullmatch(r"bytes=(\d+)-(\d*)",range_)
                if not m: self.send_error(416);return
                start=int(m[1]);end=min(end,int(m[2])) if m[2] else end
                if start>end: self.send_error(416);return
            self.send_response(206 if range_ else 200)
            self.send_header("Content-Type",media_type);self.send_header("Accept-Ranges","bytes");self.send_header("Content-Length",str(end-start+1))
            if range_: self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with audio.open("rb") as f:
                    f.seek(start);left=end-start+1
                    while left:
                        chunk=f.read(min(left,1<<20))
                        if not chunk: break
                        self.wfile.write(chunk);left-=len(chunk)
            except (BrokenPipeError,ConnectionResetError): pass
        def do_POST(self):
            if self.path!="/mark" or self.headers.get("X-Session-Token")!=token: self.send_error(403);return
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=2048: raise ValueError()
                r=json.loads(self.rfile.read(n))
                t=float(r["seconds"]);heard=float(r["heard"])
                if not 60<=heard<=t+.5 or float(r["rate"])!=1: raise ValueError()
                if r["label"] not in ("tingle","no_effect") or r["receptive"] not in ("unknown","receptive","not_receptive") or not 60<=t<=info["seconds"]+.1: raise ValueError()
                row=dict(label=r["label"],seconds=t,heard=heard,receptive=r["receptive"],dataset=info["dataset"],audio_sha=audio_hash,anchor_source=info.get("anchor_source"),anchor_group=info.get("anchor_group"),kind=kind,plan_sha=plan_hash,plan=str(plan),session=session,wall_time=time.time())
                with log.open("a") as f: f.write(json.dumps(row)+"\n")
                self.send_response(204);self.end_headers()
            except (ValueError,KeyError,TypeError): self.send_error(400)
        def log_message(self,*args): pass
    print(f"Open http://127.0.0.1:{port}/ ; Ctrl-C to quit",flush=True)
    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server: server.serve_forever()


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("listen");a.add_argument("audio");a.add_argument("--logs",required=True);a.add_argument("--port",type=int,default=8765)
    a=s.add_parser("listen-reference");a.add_argument("--cache",required=True);a.add_argument("--id",required=True);a.add_argument("--logs",required=True);a.add_argument("--port",type=int,default=8765)
    a=s.add_parser("fit");a.add_argument("--logs",required=True);a.add_argument("--out",required=True)
    a=p.parse_args()
    if a.cmd=="listen": listen(a.audio,a.logs,a.port)
    elif a.cmd=="listen-reference":
        cache=Path(a.cache);meta=cache/"dataset.json"
        d=json.loads(meta.read_text())
        matches=[r for r in d["records"] if r["split"]=="train" and r["id"]==a.id]
        if len(matches)!=1: raise ValueError("Choose a training source ID, never a held-out recording")
        r=matches[0];plan=cache/f"{r['id']}.plan.npy"
        if sha(r["path"])!=r["sha256"] or sha(plan)!=r["plan_sha"]: raise ValueError("Reference changed")
        listen(r["path"],a.logs,a.port,(plan,dict(dataset=sha(meta),seconds=r["samples"]/48000,anchor_source=r["id"],anchor_group=r.get("group",r["id"]))))
    else: fit(a.logs,a.out)


if __name__=="__main__": main()
