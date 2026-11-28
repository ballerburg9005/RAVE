"""Deterministic multi-source monitoring; never modifies training sampling."""
import random
from pathlib import Path
import numpy as np
from scipy.signal import welch

def choose_clips(cache,rows,length,count,seed):
    """Select one representative candidate per source before repeating sources.
    Cover a range of RMS, stereo differences and spectral shapes, without
    labelling any of these unsupervised features as speech or ASMR quality.
    """
    rng=random.Random(seed)
    sources={}
    for row in rows:
        if row["frames"]>=length: sources.setdefault(row["source"],[]).append(row)
    if not sources: return []
    order=sorted(sources);rng.shuffle(order)
    result=[]
    for i in range(count):
        source=order[i%len(order)]
        candidates=[]
        for _ in range(6):
            row=rng.choice(sources[source])
            x=np.load(Path(cache)/row["file"],mmap_mode="r")
            start=rng.randrange(x.shape[-1]-length+1)
            clip=np.array(x[:,start:start+length],dtype=np.float32)
            rms=float(np.sqrt(np.mean(clip**2)))
            mid=(clip[0]+clip[1])*.5;side=(clip[0]-clip[1])*.5
            side_ratio=float(np.sqrt(np.mean(side**2))/max(np.sqrt(np.mean(mid**2)),1e-8))
            # Relative change in short-time energy: an acoustic dynamics proxy.
            frames=np.array_split(clip,8,axis=1)
            energy=np.array([np.sqrt(np.mean(f*f)) for f in frames])
            dynamics=float(np.std(energy)/max(np.mean(energy),1e-8))
            candidates.append((clip,dict(source=source,file=row["file"],offset_samples=row["offset_samples"]+start,rms=rms,side_ratio=side_ratio,dynamics=dynamics)))
        # Cycle across acoustic properties, retain quiet clips too.
        key=("rms","dynamics","side_ratio")[i%3]
        candidates.sort(key=lambda c:c[1][key])
        rank=(len(candidates)//2,len(candidates)-1,len(candidates)-1,0)[i%4]
        result.append(candidates[rank])
    return result
