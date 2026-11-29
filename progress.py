"""Wall-clock forecasts based on measured completed work, not audio quality."""
import math
import time

def duration(seconds):
    if seconds is None or not math.isfinite(seconds): return "unknown"
    n=max(0,round(seconds))
    h,r=divmod(n,3600)
    m,s=divmod(r,60)
    return f"{h:02d}:{m:02d}:{s:02d}"

class Progress:
    def __init__(self,initial,goal,start,minutes=None,interval=10):
        self.initial=self.last_step=initial
        self.goal=goal
        self.start=start
        self.deadline=None if minutes is None else start+minutes*60
        self.interval=interval
        self.last_time=time.monotonic()
        self.rate=None

    def report(self,step,every=None,last_save=None,force=False,now=None,preview_interval=300):
        now=time.monotonic() if now is None else now
        dt=now-self.last_time
        if not force and dt<self.interval: return None
        if dt>0 and step>self.last_step:
            speed=(step-self.last_step)/dt
            self.rate=speed if self.rate is None else .65*self.rate+.35*speed
            self.last_time,self.last_step=now,step
        left=None if self.goal is None else max(0,self.goal-step)
        target_eta=left/self.rate if self.rate and left is not None else None
        budget=None if self.deadline is None else max(0,self.deadline-now)
        finish_eta=target_eta if budget is None else min(budget,target_eta) if target_eta is not None else budget
        projected=step+(int(self.rate*budget) if left is None else min(left,int(self.rate*budget))) if budget is not None and self.rate else None
        next_step=None
        preview_eta=None
        if every:
            next_step=(step//every+1)*every
            if self.goal is not None:next_step=min(self.goal,next_step)
            preview_eta=(next_step-step)/self.rate if self.rate else None
            if last_save is not None:
                timed=max(0,last_save+preview_interval-now)
                preview_eta=min(timed,preview_eta) if preview_eta is not None else timed
            if finish_eta is not None and preview_eta is not None and preview_eta>finish_eta:
                preview_eta=None
        data=dict(step=step,elapsed_seconds=max(0,now-self.start),steps_per_second=self.rate,
                  budget_remaining_seconds=budget,step_target_eta_seconds=target_eta,
                  finish_eta_seconds=finish_eta,projected_final_step=projected,
                  next_step_milestone=next_step,next_preview_eta_seconds=preview_eta)
        parts=[f"step={step:,}" if self.goal is None else f"step={step:,}/{self.goal:,}",f"elapsed={duration(data['elapsed_seconds'])}",
               f"rate={self.rate:.2f}/s" if self.rate is not None else "rate=warming up",
               f"finish ETA={duration(finish_eta)}" if finish_eta is not None else "no fixed finish time"]
        if budget is not None:
            parts.append(f"budget left={duration(budget)}")
            if self.goal is not None:parts.append(f"step cap ETA={duration(target_eta)}")
            if projected is not None: parts.append(f"projected final step={projected:,}")
        if every:
            parts.append(f"next preview/checkpoint ETA={duration(preview_eta)}")
            if next_step is not None and self.rate: parts.append(f"step {next_step:,} ETA={duration((next_step-step)/self.rate)}")
        print(" | ".join(parts),flush=True)
        return data
