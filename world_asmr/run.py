"""Single-GPU training, validation and generation. All paths local."""
import argparse
import copy
import json
import math
import random
import signal
import time
import tempfile
from pathlib import Path

import numpy as np
import torch
from .data import SR,EVENT,MACRO,Codec,sha,json_write
from .model import Flow,flow_loss,pool,sample,condition_diagnostic

MAX_EVENTS=1800  # 60 minutes at 0.5Hz
WINDOW=512       # 21.85 s at 48k/2048
PREFIX=128       # 5.46 s previous acoustic context
DOWNSAMPLE=MACRO*EVENT
STOP=False


def stop(*_):
    global STOP
    STOP=True


def provenance(root):
    d=json.loads((root/"dataset.json").read_text())
    if sha(root/"stats.npz")!=d["stats_sha"]:
        raise ValueError("Statistics checksum mismatch")
    return d


def cfg(kind,d):
    p,z=d["plan_dim"],d["latent_dim"]
    if kind=="macro": return dict(dim=3*p,cond=0,memdim=0,width=192,depth=5)
    if kind=="event": return dict(dim=p,cond=3*p,memdim=3*p,width=256,depth=6)
    return dict(dim=z,cond=p,memdim=3*p,width=384,depth=8,local=True)


class Corpus:
    def __init__(self,root,part):
        self.root=Path(root);self.d=provenance(self.root)
        self.stats=dict(np.load(self.root/"stats.npz"))
        self.hop=self.d["spec"]["hop"]
        self.records=[r for r in self.d["records"] if r["split"]==part]
        if not self.records: raise ValueError("Empty split")
        self.data=[]
        for r in self.records:
            sid=r["id"]
            if sha(self.root/f"{sid}.plan.npy")!=r["plan_sha"] or sha(self.root/f"{sid}.z.npy")!=r["z_sha"]:
                raise ValueError("Cache recording hash mismatch")
            p=np.load(self.root/f"{sid}.plan.npy",mmap_mode="r")
            z=np.load(self.root/f"{sid}.z.npy",mmap_mode="r")
            self.data.append((p,z))
        self.weights=[len(p)**.5 for p,z in self.data]

    def item(self,kind,rng,full_session=False):
        p,z=rng.choices(self.data,weights=self.weights,k=1)[0]
        # Random macro-aligned crop, long enough to span the full session when possible.
        maxoff=max(0,(len(p)-MAX_EVENTS)//MACRO)
        off=rng.randint(0,maxoff)*MACRO
        length=min(MAX_EVENTS,len(p)-off)
        # Most training examples retain the complete session. Some aligned crops
        # teach shorter lengths and prevent dependence on the original boundary.
        if not full_session and kind!="render" and length>=128 and rng.random()<.25:
            length=rng.randint(8,max(8,length//MACRO))*MACRO
            off+=rng.randint(0,max(0,(min(MAX_EVENTS,len(p)-off)-length)//MACRO))*MACRO
        plan=torch.from_numpy(np.array(p[off:off+length],dtype=np.float32))
        macro=pool(plan)
        pm=torch.arange(len(macro),dtype=torch.float32)*MACRO
        empty=torch.empty((1,0))
        if kind=="macro":
            x=macro; c=torch.empty(len(x),0);m=empty
            pos=pm;mp=torch.zeros(1)
        elif kind=="event":
            x=plan; c=macro[torch.arange(len(plan))//MACRO];m=macro
            pos=torch.arange(len(plan),dtype=torch.float32);mp=pm
        else:
            # Select local window from the same whole-session crop.
            lo=math.ceil(off*EVENT*SR/self.hop)
            hi=min(len(z),math.ceil((off+len(plan))*EVENT*SR/self.hop))
            a=rng.randint(lo,max(lo,hi-WINDOW));b=min(hi,a+WINDOW)
            if b<=a: raise ValueError("Empty latent segment")
            x=torch.from_numpy(((np.array(z[a:b],dtype=np.float32)-self.stats["z_mean"])/self.stats["z_std"]).astype(np.float32))
            pos=torch.arange(a,b,dtype=torch.float32)*self.hop/(EVENT*SR)-off
            c=plan[pos.long().clamp(0,len(plan)-1)]
            m=macro;mp=pm
        known=torch.zeros(len(x),dtype=torch.bool)
        if kind=="render" and rng.random()<.85 and len(x)>2:
            k=min(PREFIX,len(x)-1)
            known[:k if rng.random()<.5 else rng.randint(1,k)]=True
        elif kind!="render" and len(x)>4 and rng.random()<.25:
            # Teach whole-session gap filling as well as generation from noise.
            # The hidden interval is at least half of the current sequence.
            gap=rng.randint(max(1,len(x)//2),len(x)-1)
            start=rng.randint(0,len(x)-gap)
            known[:start]=True;known[start+gap:]=True
        return x,c,m,pos,mp,known

    def batch(self,kind,batch,rng,device,full_session=False):
        rows=[self.item(kind,rng,full_session) for _ in range(batch)]
        def pad(which):
            return torch.nn.utils.rnn.pad_sequence([r[which] for r in rows],batch_first=True).to(device)
        x,c,m,pos,mp,known=(pad(i) for i in range(6))
        valid=(torch.arange(x.shape[1])[None]<torch.tensor([len(r[0]) for r in rows])[:,None]).to(device)
        mv=(torch.arange(m.shape[1])[None]<torch.tensor([len(r[2]) for r in rows])[:,None]).to(device)
        return x,c,m,valid,mv,pos,mp,known


def atomic_save(obj,path):
    path=Path(path);temp=path.with_suffix(".tmp")
    torch.save(obj,temp);temp.replace(path)


def get_model(path,device,dataset_hash,kind):
    ck=torch.load(path,map_location="cpu",weights_only=False)
    if ck["data"]!=dataset_hash or ck["kind"]!=kind:
        raise ValueError(f"Checkpoint mismatch: {path}")
    net=Flow(**ck["config"]);net.load_state_dict(ck.get("ema",ck["model"]))
    return net.to(device).eval()


def train(args):
    global STOP
    STOP=False
    if not 0<args.hours<=168: raise ValueError("Training budget must be 0..168 cumulative hours")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_bf16_supported(): raise RuntimeError("Need BF16-capable CUDA GPU")
    torch.manual_seed(args.seed);torch.set_float32_matmul_precision("high")
    rng=random.Random(args.seed)
    ds=Corpus(args.cache,"train");val=Corpus(args.cache,"val")
    datahash=sha(ds.root/"dataset.json");config=cfg(args.kind,ds.d)
    net=Flow(**config).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.01)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    step,spent=0,0.
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        if not args.resume: raise ValueError("Checkpoint exists; use --resume")
        ck=torch.load(out,map_location="cpu",weights_only=False)
        if ck["data"]!=datahash or ck["kind"]!=args.kind or ck["config"]!=config: raise ValueError("Resume mismatch")
        net.load_state_dict(ck["model"]);ema.load_state_dict(ck.get("ema",ck["model"]));opt.load_state_dict(ck["opt"]);step=ck["step"];spent=ck["spent"]
        rng.setstate(ck["rng"]);torch.set_rng_state(ck["torch_rng"])
        if device.type=="cuda" and ck.get("cuda_rng") is not None: torch.cuda.set_rng_state(ck["cuda_rng"],device)
    start=time.monotonic();base=step
    def save():
        atomic_save(dict(kind=args.kind,data=datahash,config=config,model=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),step=step,
                         spent=spent+time.monotonic()-start,rng=rng.getstate(),torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None),out)
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    batch=args.batch or {"macro":4,"event":1,"render":4}[args.kind]
    while not STOP and spent+time.monotonic()-start < args.hours*3600 and (not args.steps or step-base<args.steps):
        net.train();opt.zero_grad(set_to_none=True)
        b=ds.batch(args.kind,batch,rng,device)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            loss=flow_loss(net,b)
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite loss; checkpoint unchanged")
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();step+=1
        with torch.no_grad():
            decay=min(.999,(step+1)/(step+10))
            torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-decay)
        if step==base+1 or step%args.log_every==0:
            print(json.dumps(dict(step=step,train=float(loss.detach()),elapsed_hours=(spent+time.monotonic()-start)/3600)),flush=True)
        if step==base+1 or step%args.save_every==0:
            net.eval()
            with torch.no_grad(),torch.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
                torch.manual_seed(505)
                vrng=random.Random(505)
                vl=[];diags=[]
                for _ in range(4):
                    vb=val.batch(args.kind,1,vrng,device)
                    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                        vl.append(float(flow_loss(ema,vb,guide_noise=0)))
                        if args.kind=="render":
                            diag=condition_diagnostic(ema,vb,ds.d.get("texture",{}).get("dim",0))
                            if diag: diags.append(diag)
                report=dict(step=step,heldout_flow_mse=sum(vl)/len(vl))
                if diags:
                    for key in ("local_advantage","texture_advantage"):
                        v=[q[key] for q in diags if q[key] is not None]
                        if v: report["heldout_"+key]=sum(v)/len(v)
                print(json.dumps(report),flush=True)
            save()
    save()


@torch.inference_mode()
def plan_generate(macro,event,n,device,steps,anchor=None,variation=1.):
    nm=math.ceil(n/MACRO)
    p=torch.arange(n,device=device,dtype=torch.float32)[None]
    mp=torch.arange(nm,device=device,dtype=torch.float32)[None]*MACRO
    empty=torch.empty(1,1,0,device=device)
    ma=pool(anchor)[None] if anchor is not None else None
    mc=sample(macro,(1,nm,macro.dim),torch.empty(1,nm,0,device=device),empty,mp,torch.zeros(1,1,device=device),steps,device,anchor=ma,variation=variation)
    # Macro dispersion channels are nonnegative; restrict only those.
    k=mc.shape[-1]//3
    mc[:,:,k:2*k]=mc[:,:,k:2*k].clamp_min(0)
    q=sample(event,(1,n,event.dim),mc[:,torch.arange(n,device=device)//MACRO],mc,p,mp,steps,device,anchor=anchor[None] if anchor is not None else None,variation=variation)
    return q[0],mc[0]


def render(net,plan,macro,frames,hop,steps,device):
    out=torch.empty((frames,net.dim),dtype=torch.float32,device="cpu")
    mp=torch.arange(len(macro),device=device,dtype=torch.float32)[None]*MACRO
    end=0
    while end<frames:
        a=max(0,end-PREFIX);b=min(frames,a+WINDOW)
        pos=torch.arange(a,b,device=device,dtype=torch.float32)[None]*hop/(SR*EVENT)
        c=plan[pos.long().clamp(0,len(plan)-1)]
        known=torch.arange(a,b,device=device)[None]<end
        kx=torch.zeros((1,b-a,net.dim),device=device)
        if end>a: kx[0,:end-a]=out[a:end].to(device)
        y=sample(net,kx.shape,c,macro[None],pos,mp,steps,device,kx,known)[0]
        if not torch.isfinite(y).all(): raise ValueError("Generated non-finite latents")
        out[end:b]=y[end-a:].cpu();end=b
        if end%4096<WINDOW or end==frames: print(f"rendered {end}/{frames} frames",flush=True)
    return out.numpy()


def generate(args):
    root=Path(args.cache);d=provenance(root);dh=sha(root/"dataset.json")
    stats=dict(np.load(root/"stats.npz"));device=torch.device(args.device)
    if sha(args.codec)!=d["spec"]["codec"]: raise ValueError("Codec doesn't match cached acoustic coordinates")
    codec=Codec(args.codec,args.device,d["spec"]["hop"],d["spec"]["margin"])
    torch.manual_seed(args.seed);torch.set_float32_matmul_precision("high")
    anchor_id=None;anchor_offset=None;anchor_group=None
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    if any(p.exists() for p in (out,out.with_suffix(".plan.npy"),out.with_suffix(".meta.json"))): raise ValueError("Refusing to overwrite")
    if args.oracle or args.reconstruct:
        sid=args.oracle or args.reconstruct
        matches=[r for r in d["records"] if r["id"]==sid and r["split"]=="val"]
        if len(matches)!=1: raise ValueError("Choose a held-out ID from dataset.json")
        r=matches[0]
        if sha(root/f"{sid}.plan.npy")!=r["plan_sha"] or sha(root/f"{sid}.z.npy")!=r["z_sha"]: raise ValueError("Held-out cache changed")
        frames=min(math.ceil(args.seconds*SR/codec.hop),math.ceil(r["samples"]/codec.hop))
        plan=torch.from_numpy(np.load(root/f"{sid}.plan.npy")[:math.ceil(frames*codec.hop/(SR*EVENT))]).to(device)
        macro=pool(plan)
        samples=min(round(args.seconds*SR),r["samples"])
    else:
        if not (args.macro and args.event): raise ValueError("Provide both planners, or --oracle / --reconstruct")
        n=math.ceil(args.seconds/EVENT)
        frames=math.ceil(args.seconds*SR/codec.hop);samples=round(args.seconds*SR)
        if not 1<=n<=MAX_EVENTS: raise ValueError("Session must be <=60 minutes")
        mnet=get_model(args.macro,device,dh,"macro");enet=get_model(args.event,device,dh,"event")
        if args.reward:
            from .feedback import load_reward,score_plan
            reward=load_reward(args.reward,dh)
        else: reward=None
        if not 1<=args.candidates<=16: raise ValueError("Candidates must be 1..16")
        if args.candidates>1 and reward is None: raise ValueError("Candidates require reward")
        candidates=[]
        prng=random.Random(args.seed)
        anchors=[]
        for r in d["records"]:
            if r["split"]!="train": continue
            ap=np.load(root/f"{r['id']}.plan.npy",mmap_mode="r")
            if len(ap)>=n: anchors.append((r["id"],ap,r["plan_sha"]))
        if not anchors:
            if not args.allow_longer_than_training:
                raise ValueError("Requested duration exceeds all training recordings; reduce seconds or explicitly allow extrapolation")
            print("WARNING: duration exceeds every training recording; using extrapolative unconditional plan")
        if args.variation>=1.: anchors=[]
        for _ in range(args.candidates):
            aid,off,anchor=None,None,None
            if anchors:
                aid,ap,expected=prng.choice(anchors)
                if sha(root/f"{aid}.plan.npy")!=expected: raise ValueError("Anchor cache changed")
                off=prng.randint(0,(len(ap)-n)//MACRO)*MACRO
                anchor=torch.from_numpy(np.array(ap[off:off+n],dtype=np.float32)).to(device)
            q,mc=plan_generate(mnet,enet,n,device,args.plan_steps,anchor,args.variation)
            score=score_plan(q.cpu().numpy(),reward) if reward is not None else 0.
            candidates.append((score,q,mc,aid,off))
        # Bounded reranking; random exploration rather than optimizer exploiting reward.
        if reward is not None and random.Random(args.seed).random()<.15: _,plan,macro,anchor_id,anchor_offset=candidates[0]
        else: _,plan,macro,anchor_id,anchor_offset=max(candidates,key=lambda c:c[0])
        if anchor_id is not None:
            anchor_group=next(r.get("group",r["id"]) for r in d["records"] if r["id"]==anchor_id)
        print("candidate reward scores", [round(c[0],4) for c in candidates])
        del mnet,enet,candidates
    if args.reconstruct:
        z=np.load(root/f"{sid}.z.npy",mmap_mode="r")[:frames]
        normalized=(z-stats["z_mean"])/stats["z_std"] if "texture" in d else None
    else:
        if not args.renderer: raise ValueError("Provide --renderer")
        net=get_model(args.renderer,device,dh,"render")
        normalized=render(net,plan,macro,frames,codec.hop,args.steps,device)
        z=normalized*stats["z_std"]+stats["z_mean"]
        del net
    plan_np=plan.cpu().numpy()
    texture_report=None
    if "texture" in d:
        from .texture import guide_metrics
        texture_report=guide_metrics(normalized,plan_np,codec.hop,stats,samples)
        print("texture guide",json.dumps(texture_report),flush=True)
    # Stage the complete audio, plan and provenance before exposing output.
    # Audio is moved last, so an interrupted decode cannot look complete.
    with tempfile.TemporaryDirectory(prefix=".render-",dir=out.parent) as td:
        staged=Path(td)/out.name
        codec.decode_to(z,staged,samples=samples)
        np.save(staged.with_suffix(".plan.npy"),plan_np)
        json_write(staged.with_suffix(".meta.json"),dict(dataset=dh,codec=d["spec"]["codec"],seed=args.seed,seconds=samples/SR,
                   oracle=args.oracle,reconstruct=args.reconstruct,anchor_source=anchor_id,anchor_group=anchor_group,anchor_start_event=anchor_offset,variation=args.variation if anchor_id else 1.,macro=sha(args.macro) if args.macro else None,event=sha(args.event) if args.event else None,
                   renderer=sha(args.renderer) if args.renderer else None,reward=sha(args.reward) if args.reward else None,
                   texture_guide=texture_report))
        if any(p.exists() for p in (out,out.with_suffix(".plan.npy"),out.with_suffix(".meta.json"))): raise FileExistsError("Output appeared while rendering")
        staged.with_suffix(".plan.npy").rename(out.with_suffix(".plan.npy"))
        staged.with_suffix(".meta.json").rename(out.with_suffix(".meta.json"))
        staged.rename(out)


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("train");t.add_argument("kind",choices=["macro","event","render"])
    for k in ("cache","out"): t.add_argument("--"+k,required=True)
    t.add_argument("--hours",type=float,required=True);t.add_argument("--steps",type=int,default=0);t.add_argument("--batch",type=int,default=0)
    t.add_argument("--lr",type=float,default=2e-4);t.add_argument("--seed",type=int,default=123);t.add_argument("--resume",action="store_true")
    t.add_argument("--save-every",type=int,default=500);t.add_argument("--log-every",type=int,default=50);t.add_argument("--device",default="cuda")
    g=sub.add_parser("generate")
    for k in ("cache","codec","out"): g.add_argument("--"+k,required=True)
    for k in ("macro","event","renderer","oracle","reconstruct","reward"): g.add_argument("--"+k)
    g.add_argument("--seconds",type=float,default=600);g.add_argument("--steps",type=int,default=24);g.add_argument("--plan-steps",type=int,default=32)
    g.add_argument("--variation",type=float,default=.55,help="Noise amount for coarse outline; 1=unconditional generation");g.add_argument("--allow-longer-than-training",action="store_true");g.add_argument("--candidates",type=int,default=1);g.add_argument("--seed",type=int,default=123);g.add_argument("--device",default="cuda")
    a=p.parse_args()
    if a.cmd=="train": train(a)
    else:
        if a.seconds<=0 or a.steps<1 or a.plan_steps<1 or not .45<=a.variation<=1. or (a.oracle and a.reconstruct): p.error("Invalid generation arguments")
        generate(a)


if __name__=="__main__": main()
