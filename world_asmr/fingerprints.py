"""Conservative candidate grouping of alternate encodes / near duplicate uploads.

Uses FFmpeg's optional Chromaprint muxer. Groups (does not delete) recordings
only when many distinctive exact landmarks support a low-bit-error alignment.
Chromaprint is music-oriented, so ASMR false negatives/positives remain possible.
"""
import collections
import subprocess
import numpy as np

# NumPy 2 accelerated bit counts; lookup fallback for older versions.
BYTE_BITS=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)


def fingerprint(path,seconds=300):
    cmd=["ffmpeg","-v","error","-i",str(path),"-map","0:a:0","-t",str(seconds),"-ac","1","-ar","11025",
         "-f","chromaprint","-fp_format","raw","pipe:1"]
    b=subprocess.check_output(cmd)
    if len(b)%4: raise ValueError("Invalid Chromaprint raw format")
    return np.frombuffer(b,dtype="<u4").copy()


def landmarks(fp):
    # Silence/static texture often produces repeating, uninformative hashes.
    if len(fp)<240 or len(np.unique(fp))<max(32,len(fp)//8): return {}
    tmp={}
    for i in range(0,len(fp)-3):
        key=fp[i:i+4].tobytes()
        tmp.setdefault(key,[]).append(i)
    return {k:v[0] for k,v in tmp.items() if len(v)==1}


def aligned_error(a,b,offset):
    # b-index = a-index + offset
    lo=max(0,-offset);hi=min(len(a),len(b)-offset)
    n=hi-lo
    if n<max(240,.70*min(len(a),len(b))): return None
    xor=np.bitwise_xor(a[lo:hi],b[lo+offset:hi+offset])
    return float(BYTE_BITS[xor.view(np.uint8)].mean()/8)


def group(records,seconds=300):
    if not 30<=seconds<=3600: raise ValueError("Fingerprint seconds must be 30..3600")
    fps=[];parents=list(range(len(records)));index=collections.defaultdict(list)
    matches=[]
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,r in enumerate(records):
        fp=fingerprint(r["path"],seconds);lm=landmarks(fp)
        votes=collections.defaultdict(collections.Counter)
        for k,pos in lm.items():
            # Ignore extremely common shingles across the corpus.
            if len(index[k])>16: continue
            for j,prev in index[k]:
                votes[j][pos-prev]+=1
        for j,c in votes.items():
            offset,v=c.most_common(1)[0]
            if v<8: continue
            err=aligned_error(fps[j],fp,offset)
            if err is not None and err<=.07:
                parents[find(i)]=find(j)
                matches.append(dict(a=records[j]["id"],b=r["id"],shared_landmarks=v,bit_error=err))
        for k,pos in lm.items(): index[k].append((i,pos))
        fps.append(fp)
        print("fingerprinted",r["id"],"(distinctive landmarks",len(lm),")",flush=True)
    ids=collections.defaultdict(list)
    for i in range(len(records)): ids[find(i)].append(i)
    # Stable group ID independent of randomized input order.
    for g in ids.values():
        gid=min(records[i]["id"] for i in g)
        for i in g: records[i]["group"]=gid
    return matches
