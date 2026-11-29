"""Reference-relative stride artifact penalty; training only, no audio filtering."""
import torch

def excess_grid_loss(reference, prediction, periods):
    # [B,2,T]. Measure modulation of first-difference power at each
    # synthesis phase. The reference itself sets the permitted modulation.
    # Common relative energy floor limits penalties on inaudible branches.
    with torch.autocast(device_type=reference.device.type,enabled=False):
        dx=reference.float().diff(dim=-1)
        dy=prediction.float().diff(dim=-1)
        terms=[]
        for period in periods:
            n=dx.shape[-1]//period
            if n<4:continue
            def folded(d):
                return d[...,:n*period].reshape(*d.shape[:-1],n,period).square().mean(-2)
            a=folded(dx).detach()
            b=folded(dy)
            floor=(a.mean(-1,keepdim=True)*.01).clamp_min(1e-12)
            def cv(v):
                mean=v.mean(-1,keepdim=True)
                centered=(v-mean)/(mean+floor)
                return (centered.square().mean(-1)+1e-8).sqrt()
            terms.append((cv(b)-cv(a)).relu().square().mean())
        return torch.stack(terms).mean() if terms else prediction.float().sum()*0.
