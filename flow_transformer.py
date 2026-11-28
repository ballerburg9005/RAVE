"""Continuous audio rectified-flow transformer, DiT-style AdaLN-Zero.
Based on architectural principles in Peebles & Xie (ICCV 2023);
new weights, no external pretrained model or text conditioning.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def timestep_embedding(t,width):
    f=torch.exp(-math.log(10000)*torch.arange(width//2,device=t.device)/max(1,width//2-1))
    z=t.float()[:,None]*1000*f
    return torch.cat([z.sin(),z.cos()],-1)

def rotary(x):
    n,d=x.shape[-2:]
    theta=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*torch.exp(
        -math.log(10000)*torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    a,b=x[...,0::2],x[...,1::2]
    c,s=theta.cos().to(x.dtype),theta.sin().to(x.dtype)
    return torch.stack([a*c-b*s,a*s+b*c],-1).flatten(-2)

class Attention(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.heads=heads;self.d=width//heads
        self.qkv=nn.Linear(width,3*width);self.out=nn.Linear(width,width)
        self.qnorm=nn.RMSNorm(self.d);self.knorm=nn.RMSNorm(self.d)
    def forward(self,x):
        b,n,w=x.shape
        q,k,v=self.qkv(x).reshape(b,n,3,self.heads,self.d).permute(2,0,3,1,4).unbind(0)
        q=rotary(self.qnorm(q).to(v.dtype));k=rotary(self.knorm(k).to(v.dtype))
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        return self.out(y.transpose(1,2).reshape(b,n,w))

class Block(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.norm1=nn.LayerNorm(width,elementwise_affine=False,eps=1e-6)
        self.norm2=nn.LayerNorm(width,elementwise_affine=False,eps=1e-6)
        self.attn=Attention(width,heads)
        self.mlp_in=nn.Linear(width,6*width);self.mlp_out=nn.Linear(3*width,width)
        self.mod=nn.Sequential(nn.SiLU(),nn.Linear(width,6*width))
        nn.init.zeros_(self.mod[-1].weight);nn.init.zeros_(self.mod[-1].bias)
    def forward(self,x,c):
        s1,a1,g1,s2,a2,g2=self.mod(c).chunk(6,-1)
        x=x+g1[:,None]*self.attn(self.norm1(x)*(1+a1[:,None])+s1[:,None])
        u,v=self.mlp_in(self.norm2(x)*(1+a2[:,None])+s2[:,None]).chunk(2,-1)
        return x+g2[:,None]*self.mlp_out(F.silu(u)*v)

class FlowTransformer(nn.Module):
    def __init__(self,width=256,layers=8,dim=64,patch=4,conditional=True,architecture="dit"):
        super().__init__()
        if width%32 or width<32 or layers<1 or patch<1:raise ValueError("Invalid DiT geometry")
        self.width,self.dim,self.patch,self.conditional=width,dim,patch,conditional
        heads=max(1,width//64)
        if width%heads:heads=4 if width%4==0 else 1
        if (width//heads)%2:raise ValueError("RoPE needs even head width")
        self.input=nn.Linear(dim*patch,width)
        self.time=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.mask_embedding=nn.Linear(1,width,bias=False) if conditional else None
        self.blocks=nn.ModuleList(Block(width,heads) for _ in range(layers))
        self.final_norm=nn.LayerNorm(width,elementwise_affine=False,eps=1e-6)
        self.final_mod=nn.Sequential(nn.SiLU(),nn.Linear(width,2*width))
        self.output=nn.Linear(width,dim*patch)
        nn.init.zeros_(self.final_mod[-1].weight);nn.init.zeros_(self.final_mod[-1].bias)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,x,t,known=None):
        b,n,d=x.shape
        if n%self.patch or d!=self.dim:raise ValueError("Invalid latent patch shape")
        h=self.input(x.reshape(b,n//self.patch,d*self.patch))
        c=self.time(timestep_embedding(t,self.width))
        if self.conditional:
            mask=torch.zeros((b,n),device=x.device) if known is None else known.float()
            h=h+self.mask_embedding(mask.reshape(b,n//self.patch,self.patch).mean(-1,keepdim=True))
        elif known is not None:raise ValueError("Unconditional prior")
        for block in self.blocks:h=block(h,c)
        shift,scale=self.final_mod(c).chunk(2,-1)
        h=self.final_norm(h)*(1+scale[:,None])+shift[:,None]
        return self.output(h).reshape(b,n,d)
