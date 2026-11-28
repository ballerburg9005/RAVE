"""Prior training and evaluation helpers. No pretrained dependencies."""
import copy
import torch

class EMA:
    def __init__(self,model,decay=.999):
        if not 0<=decay<1: raise ValueError("EMA decay must be in [0,1)")
        self.decay=decay
        self.model=copy.deepcopy(model).eval().requires_grad_(False)
    @torch.no_grad()
    def update(self,model,step):
        decay=min(self.decay,(1+step)/(10+step))
        # foreach minimizes Python/kernel overhead; params remain FP32.
        torch._foreach_lerp_(list(self.model.parameters()),list(model.parameters()),1-decay)
        for target,source in zip(self.model.buffers(),model.buffers()):
            target.copy_(source)
    def state_dict(self): return self.model.state_dict()
    def load_state_dict(self,state): self.model.load_state_dict(state)

def flow_times(batch,device,generator=None,distribution="uniform"):
    uniform=torch.rand(batch,device=device,generator=generator)
    if distribution=="uniform": return uniform
    if distribution!="logit-normal": raise ValueError("Unknown time distribution")
    # Keep coverage of very low/high noise; mixed rather than pure logit-normal.
    centered=torch.randn(batch,device=device,generator=generator).sigmoid()
    return torch.where(torch.rand(batch,device=device,generator=generator)<.2,uniform,centered)

@torch.inference_mode()
def validate_flow(model,x,seed=42):
    """Matched-noise comparisons; no claim of subjective audio quality.
    t=0 data, t=1 noise. Shuffled prefixes preserve their marginal distribution.
    """
    b,n,d=x.shape
    generator=torch.Generator(device=x.device).manual_seed(seed)
    noise=torch.randn(x.shape,device=x.device,generator=generator)
    target=noise-x
    prefix=max(0,(n//model.patch//2)*model.patch)
    known=(torch.arange(n,device=x.device)[None,:]<prefix).expand(b,-1)
    out={}
    for tval in (.1,.5,.9,.99):
        t=torch.full((b,),tval,device=x.device)
        mixed=x*(1-tval)+noise*tval
        # Analytic optimal velocity for i.i.d. standard Gaussian data; useful
        # simple reference, not a universal lower bound for correlated latents.
        gaussian=(2*tval-1)/((1-tval)**2+tval**2)*mixed
        key=f"t{tval:.2f}"
        unconditional=model(mixed,t).float()
        out["unconditional/"+key]=(unconditional-target).square().mean().item()
        out["gaussian_baseline/"+key]=(gaussian-target).square().mean().item()
        if model.conditional and prefix>0:
            correct=torch.where(known[...,None],x,mixed)
            disrupted=correct.clone()
            # Reverse the order of whole patches, keeping within-patch detail.
            shuffled=x[:,:prefix].reshape(b,-1,model.patch,d).flip(1).reshape(b,prefix,d)
            disrupted[:,:prefix]=shuffled
            def error(inp):
                return (model(inp,t,known).float()[:,prefix:]-target[:,prefix:]).square().mean().item()
            out["correct_prefix/"+key]=error(correct)
            out["reversed_prefix/"+key]=error(disrupted)
            out["prefix_gain/"+key]=out["reversed_prefix/"+key]-out["correct_prefix/"+key]
    return out

@torch.inference_mode()
def temporal_features(x,fps):
    """Input [B,T,D] standardized latents; report mean over sequences."""
    x=x.float()
    out={"mean_abs":x.abs().mean().item(),"std":x.std(unbiased=False).item(),
         "mean_bias_rms":x.mean((0,1)).square().mean().sqrt().item()}
    centered=x-x.mean(dim=1,keepdim=True)
    for seconds in (.1,1,5,15,30):
        lag=max(1,round(fps*seconds))
        if lag>=x.shape[1]: continue
        a,b=centered[:,:-lag],centered[:,lag:]
        corr=(a*b).sum()/((a.square().sum()*b.square().sum()).sqrt().clamp_min(1e-12))
        out[f"correlation_{seconds:g}s"]=corr.item()
        out[f"delta_rms_{seconds:g}s"]=(x[:,lag:]-x[:,:-lag]).square().mean().sqrt().item()
    return out


def shuffle_older_prefix(prefix,patch,fps,keep_seconds=2.,block_seconds=2.,seed=42):
    """Permute contiguous same-window blocks, preserving the immediate history.
    Return None if there is insufficient earlier history for a real ablation.
    """
    import math
    b,n,d=prefix.shape
    keep=math.ceil(keep_seconds*fps/patch)*patch
    block=max(patch,round(block_seconds*fps/patch)*patch)
    count=(n-keep)//block
    if count<2:return None
    start=n-keep-count*block
    rng=torch.Generator(device=prefix.device).manual_seed(seed)
    result=prefix.clone()
    identity=torch.arange(count,device=prefix.device)
    for i in range(b):
        order=torch.randperm(count,generator=rng,device=prefix.device)
        if torch.equal(order,identity):order=order.roll(1)
        result[i,start:n-keep]=prefix[i,start:n-keep].reshape(count,block,d)[order].reshape(-1,d)
    return result


@torch.inference_mode()
def validate_history(model,x,fps,seed=42,keep_seconds=(2.,),times=(.9,.99,1.)):
    """Paired high-noise flow errors by example, protected context and horizon.
    Target, noise, mask and every unknown frame are identical across conditions.
    Positive gain means intact older history reduces velocity MSE.
    """
    if not model.conditional:return {}
    b,n,d=x.shape
    prefix=(n//model.patch//2)*model.patch
    if not prefix:return {}
    variants={k:shuffle_older_prefix(x[:,:prefix],model.patch,fps,k,seed=seed+101)
              for k in keep_seconds}
    variants={k:v for k,v in variants.items() if v is not None}
    if not variants:return {}
    horizons=[(lo,hi,round(lo*fps),round(hi*fps)) for lo,hi in ((0,2),(2,5),(5,15))]
    horizons=[(lo,hi,a,z) for lo,hi,a,z in horizons if z<=n-prefix and z>a]
    if not horizons:return {}
    g=torch.Generator(device=x.device).manual_seed(seed)
    noise=torch.randn(x.shape,device=x.device,generator=g)
    target=noise-x
    known=(torch.arange(n,device=x.device)[None,:]<prefix).expand(b,-1)
    out={}
    for time in times:
        t=torch.full((b,),time,device=x.device)
        correct=torch.where(known[...,None],x,x*(1-time)+noise*time)
        good=(model(correct,t,known).float()-target).square().mean(-1)
        for keep,shuffled in variants.items():
            disrupted=correct.clone()
            disrupted[:,:prefix]=shuffled
            bad=(model(disrupted,t,known).float()-target).square().mean(-1)
            for lo,hi,a,z in horizons:
                key=f"keep{keep:g}s/{lo}-{hi}s/t{time:.2f}"
                gerr=good[:,prefix+a:prefix+z].mean(-1)
                berr=bad[:,prefix+a:prefix+z].mean(-1)
                for label,value in (("intact",gerr),("shuffled",berr),("gain",berr-gerr)):
                    out[label+"/"+key]=value.cpu().tolist()
    return out
