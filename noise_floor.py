#!/usr/bin/env python3
"""Audacity review reel of likely noise-floor excerpts. No denoising.

Accept the native 48 kHz PCM cache (fast, no decoding) or a directory of
original media. Rank locally quiet, comparatively stationary windows within
each recording. Breathing and other quiet ASMR can still be selected: listen
and remove them manually. The WAV is a review reel, NOT a training dataset.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

SR = 48000
FRAME = SR // 10
CHUNK = SR * 120
EXT = {".wav", ".flac", ".mp3", ".opus", ".ogg", ".m4a", ".aac",
       ".webm", ".mp4", ".mkv", ".mov", ".avi", ".m4v", ".wma", ".aiff"}


def rank_windows(x, seconds):
    """Return (score, start sample, loud-ear RMS dBFS) in ascending order.
    Input: unmodified stereo PCM [channels, samples]. No spectral filtering.
    Score is a heuristic, not an ASMR/noise classification.
    """
    n = x.shape[1] // FRAME
    blocks = round(seconds * 10)
    if n < blocks:
        return []
    a = x[:, :n * FRAME].reshape(2, n, FRAME)
    # 100 ms measurements on both ears; don't choose quiet-left/loud-right.
    power = np.einsum("cnk,cnk->cn", a, a, dtype=np.float64) / FRAME
    rms = np.sqrt(np.maximum(power, 0)).max(axis=0)
    peak = np.max(np.abs(a), axis=(0, 2))
    db = 20 * np.log10(np.maximum(rms, 1e-12))
    p_db = 20 * np.log10(np.maximum(peak, 1e-12))
    result = []
    for i in range(0, n - blocks + 1, 10):  # one-second search stride
        d = db[i:i+blocks]
        p = p_db[i:i+blocks]
        if not np.isfinite(d).all() or not np.isfinite(p).all():
            continue
        # Skip digital silence, nearly silent padding, and clips that contain
        # a substantial muted interval. Do not mistake silence for noise.
        if np.min(d) < -110 or np.max(p) > -1:
            continue
        lo, med, hi = np.percentile(d, [10, 50, 90])
        # Prefer uniformly quiet intervals; penalize intermittent activity,
        # isolated attacks, and changes in level, without changing waveform.
        crest = max(0., float(np.max(p) - med) - 15.)
        score = float(hi + .65 * (hi-lo) + .35 * crest)
        result.append((score, i*FRAME, float(med)))
    return sorted(result)


def cache_sources(root):
    m = json.loads((root/"manifest.json").read_text())
    if m.get("kind") != "pcm-v1" or m.get("sample_rate") != SR:
        raise ValueError("Use a native 48 kHz pcm-v1 cache")
    groups = {}
    for e in m["entries"]:
        groups.setdefault(e["source"], []).append(e)
    for name, rows in sorted(groups.items()):
        def blocks(rows=rows):
            for e in sorted(rows, key=lambda v: v["offset_samples"]):
                x = np.load(root/e["file"], mmap_mode="r", allow_pickle=False)
                if x.ndim != 2 or x.shape[0] != 2:
                    raise ValueError("Expected stereo cache chunk")
                yield int(e["offset_samples"]), x
        yield name, blocks()


def raw_blocks(path):
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                                    "-show_entries", "stream=channels", "-of", "json", str(path)])
    streams = json.loads(probe).get("streams", [])
    if not streams or streams[0].get("channels") != 2:
        raise ValueError("No stereo audio stream")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
           "-vn", "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        try:
            offset = 0
            while True:
                raw = p.stdout.read(CHUNK*8)
                if not raw:
                    break
                if len(raw) % 8:
                    raise ValueError("Truncated stereo PCM")
                x = np.frombuffer(raw, dtype="<f4").reshape(-1, 2).T
                yield offset, x
                offset += x.shape[1]
            if p.wait():
                raise ValueError("FFmpeg decode failed")
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.kill()
            p.wait()


def raw_sources(root, excluded):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXT and path.resolve() not in excluded:
            yield str(path.relative_to(root)), raw_blocks(path)


def select(blocks, seconds, count):
    length = round(seconds*SR)
    # Keep only the best disjoint candidates from each 120-second block.
    # No entire recording is held in memory. Offset is in source samples.
    best = []
    for offset, x in blocks:
        local = []
        for score, start, db in rank_windows(x, seconds):
            if any(abs(start-v) < length for v in local):
                continue
            local.append(start)
            best.append((score, offset+start, db, x[:,start:start+length].T.copy()))
            if len(local) >= count:
                break
        best.sort(key=lambda c: (c[0], c[1]))
        # Blocks from the cache and raw decoder are nonoverlapping.
        del best[count:]
    return best


def make_reel(root, output, seconds=6., gap=4., count=1):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise ValueError("Input must be a directory")
    if seconds < 5 or gap < 1 or count < 1 or not math.isfinite(seconds+gap):
        raise ValueError("Use --seconds >= 5, --gap >= 1, --per-file >= 1")
    if abs(seconds*10-round(seconds*10)) > 1e-7:
        raise ValueError("--seconds must be a multiple of 0.1")
    if output.suffix.lower() != ".wav":
        raise ValueError("Output must end in .wav")
    labels = output.with_suffix(".labels.txt")
    manifest = output.with_suffix(".candidates.json")
    if any(p.exists() for p in (output, labels, manifest)):
        raise ValueError("Choose a new output filename (will not overwrite)")
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = cache_sources(root) if (root/"manifest.json").is_file() else raw_sources(root,{output})
    silence = np.zeros((round(gap*SR),2),np.float32)
    entries = []
    cursor = 0
    with sf.SoundFile(output,mode="w",samplerate=SR,channels=2,subtype="FLOAT",format="WAV") as out:
        for i,(name,blocks) in enumerate(sources,1):
            try:
                candidates = select(blocks,seconds,count)
            except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as e:
                print(f"[{i}] skipped {name}: {e}",file=sys.stderr,flush=True)
                continue
            print(f"[{i}] {len(candidates)} candidate(s): {name}",flush=True)
            for score,start,db,audio in candidates:
                if entries:
                    out.write(silence)
                    cursor += len(silence)
                begin=cursor/SR
                out.write(audio)
                cursor += len(audio)
                entries.append(dict(id=len(entries)+1,source=name,source_start_seconds=start/SR,
                                    reel_start_seconds=begin,reel_end_seconds=cursor/SR,
                                    median_louder_ear_dbfs=db,score=score))
            out.flush()
    with labels.open("w",encoding="utf-8") as f:
        for e in entries:
            title=e["source"].replace("\t"," ").replace("\n"," ").replace("\r"," ")
            f.write(f"{e['reel_start_seconds']:.6f}\t{e['reel_end_seconds']:.6f}\t{e['id']:03d} | {title} @ {e['source_start_seconds']:.1f}s | {e['median_louder_ear_dbfs']:.1f} dBFS\n")
    manifest.write_text(json.dumps(dict(kind="noise-floor-review-only",sample_rate=SR,
                                       seconds=seconds,gap_seconds=gap,candidates=entries),indent=2)+"\n",encoding="utf-8")
    print(f"Saved {len(entries)} candidates, {len(entries)*seconds/60:.2f} minutes of audio, {cursor/SR/60:.2f} minute review reel: {output}",flush=True)
    print(f"Audacity: import WAV, optionally File > Import > Labels: {labels}",flush=True)
    print("Listen carefully and discard breathing, friction, movement and intentional sounds. Do not train on this reel or its digital separators.",flush=True)
    return entries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="Native pcm48 cache or directory of original stereo media")
    p.add_argument("output",type=Path,help="New review reel WAV")
    p.add_argument("--seconds",type=float,default=6.,help="Candidate duration (minimum 5s)")
    p.add_argument("--gap",type=float,default=4.,help="Digital silence between candidates")
    p.add_argument("--per-file",type=int,default=1,help="Best nonoverlapping candidates per original recording")
    a=p.parse_args()
    try:
        make_reel(a.input,a.output,a.seconds,a.gap,a.per_file)
    except (OSError,ValueError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
