"""A whole-session behavior planner + prefix-inpainting acoustic flow renderer."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def pos(t, width):
    freq = torch.exp(-math.log(10000)*torch.arange(width//2,device=t.device,dtype=torch.float32)/(width//2))
    a = t.float()[...,None]*freq
    return torch.cat((a.sin(),a.cos()),-1)


def pool(plan, group=8):
    """Pooled macro mean, variability and temporal trend; no learned acoustic bottleneck."""
    n = (len(plan)+group-1)//group
    return torch.stack([torch.cat((x.mean(0),x.std(0,unbiased=False),x[-1]-x[0])) for x in plan.split(group)[:n]])


class Block(nn.Module):
    def __init__(self, width, heads, cross, local=False):
        super().__init__()
        self.a=nn.LayerNorm(width);self.b=nn.LayerNorm(width)
        self.self_attn=nn.MultiheadAttention(width,heads,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(width,width*3),nn.GELU(),nn.Linear(width*3,width))
        self.cross=cross
        self.local=local
        if local:
            self.local_norm=nn.LayerNorm(width)
            self.local_conv=nn.Conv1d(width,width,7,padding=3,groups=width)
            self.local_out=nn.Linear(width,width)
        if cross:
            self.c=nn.LayerNorm(width)
            self.cross_attn=nn.MultiheadAttention(width,heads,batch_first=True)

    def forward(self,x,valid,mem,memvalid):
        if self.local:
            l=self.local_norm(x)*valid[...,None]
            x=x+self.local_out(F.gelu(self.local_conv(l.transpose(1,2)).transpose(1,2)))
        z=self.a(x)
        x=x+self.self_attn(z,z,z,key_padding_mask=~valid,need_weights=False)[0]
        if self.cross:
            x=x+self.cross_attn(self.c(x),mem,mem,key_padding_mask=~memvalid,need_weights=False)[0]
        return x+self.ff(self.b(x))


class Flow(nn.Module):
    def __init__(self, dim, cond, memdim, width, depth, heads=8, local=False):
        super().__init__()
        self.dim,self.cond,self.memdim,self.width=dim,cond,memdim,width
        self.local=local
        self.x=nn.Linear(dim+cond+1,width)
        self.time=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.mem=nn.Linear(memdim,width) if memdim else None
        self.blocks=nn.ModuleList(Block(width,heads,bool(memdim and i%2==0),local) for i in range(depth))
        self.y=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,dim))

    def forward(self,x,t,known,cond,mem,valid,memvalid,positions,mempos):
        h=self.x(torch.cat((x,cond,known[...,None].to(x.dtype)),-1))
        h=h+pos(positions,self.width).to(h.dtype)+self.time(pos(t*1000,self.width).to(h.dtype))[:,None]
        if self.local:
            h=h+pos(torch.arange(x.shape[1],device=x.device),self.width)[None].to(h.dtype)
        m=self.mem(mem)+pos(mempos,self.width).to(h.dtype) if self.mem is not None else None
        for b in self.blocks:
            h=b(h,valid,m,memvalid)
        return self.y(h)


def flow_loss(net,b,guide_noise=.05):
    x,cond,mem,valid,mvalid,positions,mp,known=b
    if cond.shape[-1]:
        cond=cond+torch.randn_like(cond)*guide_noise
    if mem.shape[-1]:
        mem=mem+torch.randn_like(mem)*guide_noise
    t=torch.rand(len(x),device=x.device)
    eps=torch.randn_like(x)
    mix=(1-t[:,None,None])*x+t[:,None,None]*eps
    mix=torch.where(known[...,None],x,mix)
    pred=net(mix,t,known,cond,mem,valid,mvalid,positions,mp)
    mask=(valid & ~known)[...,None]
    residual=pred.float()-(eps-x).float()
    loss=(residual.square()*mask).sum()/((mask.sum()*x.shape[-1]).clamp_min(1))
    # Fixed positive quadratic weighting of nearby latent transitions,
    # not a waveform loss or an extra latent stream.
    if net.local:
        for lag,w in ((1,.10),(4,.05)):
            if x.shape[1]>lag:
                pair=mask[:,lag:] & mask[:,:-lag]
                diff=residual[:,lag:]-residual[:,:-lag]
                loss=loss+w*(diff.square()*pair).sum()/((pair.sum()*x.shape[-1]).clamp_min(1))
    return loss


@torch.inference_mode()
def sample(net,shape,cond,mem,positions,mempos,steps,device,known_x=None,known=None,anchor=None,variation=1.):
    """Heun integration from Gaussian at t=1 toward data at t=0."""
    x=torch.randn(shape,device=device)
    if not 0<variation<=1: raise ValueError("Variation must be in (0,1]")
    if anchor is not None:
        if tuple(anchor.shape)!=tuple(shape): raise ValueError("Anchor shape mismatch")
        x=(1-variation)*anchor+variation*x
    else: variation=1.
    valid=torch.ones(shape[:2],device=device,dtype=torch.bool)
    mv=torch.ones(mem.shape[:2],device=device,dtype=torch.bool)
    if known is None:
        known=torch.zeros_like(valid);known_x=torch.zeros_like(x)
    x=torch.where(known[...,None],known_x,x)
    def vel(y,t):
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            return net(y,torch.full((shape[0],),t,device=device),known,cond,mem,valid,mv,positions,mempos).float()
    for i in range(steps):
        dt=variation/steps
        t=variation-i*dt
        v=vel(x,t)
        trial=torch.where(known[...,None],known_x,x-dt*v)
        x=trial if i==steps-1 else torch.where(known[...,None],known_x,x-dt*(v+vel(trial,t-dt))/2)
    return x
