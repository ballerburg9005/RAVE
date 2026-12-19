"""CPU integration checks using real installed upstream implementations.

Random-weight RAVE/BEATs, for API/shape compatibility only. No ASMR weights
are downloaded, and no claims about reconstruction or artist quality are made.
"""
import argparse
import tempfile
from pathlib import Path
import numpy as np
import torch
from .data import Codec,Beats,event_features,SR


def rave_check(root):
    import gin
    import cached_conv as cc
    import rave
    import rave.scripting
    from rave.version import __version__
    if not __version__.startswith("2.4"):
        raise RuntimeError(f"Expected archived RAVE 2.4.x, got {__version__}")
    cc.use_cached_conv(False)
    config=Path(rave.__file__).parent/"configs/v2.gin"
    gin.parse_config_files_and_bindings([str(config)],["SAMPLING_RATE=48000","RAVE.n_channels=2","PHASE_1_DURATION=60000"])
    m=rave.RAVE().eval()
    for mod in m.modules():
        if hasattr(mod,"weight_g"):
            torch.nn.utils.remove_weight_norm(mod)
    s=rave.scripting.VariationalScriptedRAVE(pretrained=m,channels=2,fidelity=None,latent_size=128,use_pca=False).eval()
    x=torch.zeros(1,2,2**14)
    s.init_cache(x)
    s.decode(s.encode(x))
    rave.scripting._clear_streaming_caches(s,stft=False)
    p=root/"random-rave.ts"
    rave.scripting._safe_export_to_ts(s,p)
    c=Codec(p,"cpu",2048,96)
    pcm=np.random.default_rng(1).normal(0,.002,(2048*130+35,2)).astype(np.float32)
    z=c.encode(pcm,block=64)
    assert z.shape==(131,128)
    c.decode_to(z,root/"random.wav",block=80,samples=len(pcm))
    print(f"PASS real RAVE {__version__} randomly initialized v2 stereo, 128D raw export, chunked encode/decode")


def beats_check(root,code):
    import sys
    sys.path.insert(0,str(Path(code).resolve()))
    from BEATs import BEATs,BEATsConfig
    cfg=BEATsConfig(dict(input_patch_size=16,embed_dim=64,encoder_layers=2,encoder_embed_dim=64,
                         encoder_ffn_embed_dim=128,encoder_attention_heads=4,conv_pos=32,conv_pos_groups=8))
    m=BEATs(cfg).eval()
    p=root/"random-beats.pt"
    torch.save(dict(cfg=cfg.__dict__,model=m.state_dict()),p)
    t=Beats(code,p,"cpu")
    x=np.random.default_rng(2).normal(0,.01,(SR*5,2)).astype(np.float32)
    f=event_features(x,t,batch=2)
    assert f.shape==(3,104) and np.isfinite(f).all()
    print("PASS official BEATs small random model, checkpoint API, resampling, real 16k fbank and features")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rave",action="store_true");p.add_argument("--beats-code")
    a=p.parse_args()
    if not a.rave and not a.beats_code: p.error("Select at least one integration check")
    torch.set_num_threads(2);torch.manual_seed(41)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        if a.rave: rave_check(root)
        if a.beats_code: beats_check(root,a.beats_code)
    print("Random weights only: no training or ASMR quality claim.")


if __name__=="__main__": main()
