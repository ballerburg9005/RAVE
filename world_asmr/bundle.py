"""Train initial useful checkpoints, then resume the same renderer."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .data import sha


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["preview","final"])
    for k in ("cache","codec","out"): p.add_argument("--"+k,required=True)
    p.add_argument("--macro-hours",type=float,default=6)
    p.add_argument("--event-hours",type=float,default=6)
    p.add_argument("--preview-hours",type=float,default=4)
    p.add_argument("--render-hours",type=float,default=168)
    p.add_argument("--renderer-batch",type=int,default=4)
    p.add_argument("--device",default="cuda")
    p.add_argument("--skip-preflight",action="store_true",help="Explicitly use requested batches instead of hardware-verified choices")
    a=p.parse_args()
    if not (0<a.macro_hours<=12 and 0<a.event_hours<=12 and 0<a.preview_hours<=a.render_hours<=168):
        p.error("Invalid cumulative budgets")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    root=Path(a.cache);d=json.loads((root/"dataset.json").read_text())
    if d["spec"]["codec"]!=sha(a.codec): raise ValueError("Codec differs from cache")
    batches={"macro":4,"event":1,"render":a.renderer_batch}
    if not a.skip_preflight:
        from .preflight import profile,verify_report
        from .data import json_write
        report=out/"preflight.json"
        if report.exists():
            r=verify_report(json.loads(report.read_text()),root,a.codec,a.device,a.renderer_batch)
        else:
            r=profile(root,a.codec,a.device,a.renderer_batch)
            json_write(report,r)
        batches={k:v["batch"] for k,v in r["stages"].items()}
        print("Hardware-checked batches:",batches,flush=True)
    def call(module,*args):
        subprocess.run([sys.executable,"-m",module,*map(str,args)],check=True)
    def train(kind,h,batch=0):
        ck=out/f"{kind}.pt"
        cmd=["train",kind,"--cache",root,"--out",ck,"--hours",h,"--device",a.device]
        if batch: cmd.extend(["--batch",batch])
        if ck.exists(): cmd.append("--resume")
        call("world_asmr.run",*cmd)
    def generate(label,extra,seconds):
        seconds=min(seconds,max(r["samples"] for r in d["records"] if r["split"]=="train")/48000)
        ck=out/"render.pt"
        tag=sha(ck)[:10]
        path=out/f"{label}-{tag}.wav"
        if path.exists() and path.with_suffix(".plan.npy").exists() and path.with_suffix(".meta.json").exists():
            print("Already generated",path);return
        call("world_asmr.run","generate","--cache",root,"--codec",a.codec,"--renderer",ck,"--out",path,"--seconds",seconds,"--device",a.device,*extra)
        call("world_asmr.audit","--cache",root,path)
    if a.stage=="preview":
        train("macro",a.macro_hours,batches["macro"])
        train("event",a.event_hours,batches["event"])
        train("render",a.preview_hours,batches["render"])
        sid=next(r["id"] for r in d["records"] if r["split"]=="val")
        generate("oracle",["--oracle",sid],60)
        generate("free",["--macro",out/"macro.pt","--event",out/"event.pt"],90)
        print("Listen to oracle and free previews. If coherent and promising, run final. No models are restarted.")
    else:
        if not all((out/f"{kind}.pt").exists() for kind in ("macro","event","render")): raise ValueError("Run preview first")
        train("render",a.render_hours,batches["render"])
        generate("final",["--macro",out/"macro.pt","--event",out/"event.pt"],600)


if __name__=="__main__": main()
