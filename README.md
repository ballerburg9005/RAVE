# ASMR Generator (experimental)

An offline, self-supervised stereo ASMR generation research project, not a real-time instrument or a RAVE distribution. The original RAVE source remains on the archive/upstream-rave branch and in Git history. No old RAVE checkpoints are compatible.

## Target: new ASMR-trained stereo codec and new prior

Both models must learn new weights from actual ASMR recordings. Reuse established architectural designs and validated implementation components rather than inventing everything from scratch. First target a 12 kHz stereo ultra-fast preview, then 24 kHz and 48 kHz fidelity tiers; low-rate results test engineering and sequence learning, not full-band ASMR efficacy. The final high-quality model must retain high-frequency whisper/mouth/rustle textures and stereo spatial cues. RAVE is an architectural reference, not a runtime dependency; its complete source is preserved on [archive/upstream-rave](https://github.com/ballerburg9005/RAVE/tree/archive/upstream-rave). See [RESEARCH.md](RESEARCH.md) for the mandatory design, fast preview and HQ acceptance tests.

**Status:** the custom waveform codec is not implemented yet. The independent flow prior and SAME-S adapter below are only an optional plumbing/control experiment. A general-purpose codec cannot validate or refute the ASMR hypothesis. Do not spend substantial compute on this control if its reconstructions are inadequate.

## Optional control: frozen stereo codec + small long-context flow prior

Use local audio/video recordings you have permission to process. No transcripts, text prompts, DAW, VST, Max, Pure Data, or model exports are required. The pretrained SAME-S codec is a candidate, not a validated ASMR codec. It is downloaded separately under the Stability AI Community License; review https://huggingface.co/stabilityai/SAME-S before use.

Linux, Python 3.11, FFmpeg/ffprobe, RTX 3090 (24 GB). Install CUDA-enabled PyTorch first. Stable Audio 3 currently documents torch 2.7.1; use a matching CUDA wheel and install its Python library, not its full application or UI.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install 'git+https://github.com/Stability-AI/stable-audio-3.git'
python asmr.py --help
python -m unittest discover -s tests
```

First listen to the reconstruction: if spatial cues, whisper intelligibility, or soft transients are destroyed by this codec, do not train the prior.

```bash
python asmr.py reconstruct example.webm reconstructed.wav --seconds 30
python asmr.py prepare /path/to/recordings cache --limit 12
python asmr.py train cache runs/preview.pt --seconds 30 --steps 1000 --minutes 30
python asmr.py generate runs/preview.pt preview.wav --seed 123
python asmr.py mark preview.wav 18.5 --score 1
```

For a full 60-second context, start a new run with --seconds 60 (default), rather than increasing the waveform network's receptive field. Use --width 256 --layers 8 only after the cheap 128-wide, four-layer baseline passes listening tests. --minutes caps training loop time, not preprocessing, imports, startup or checkpoint writing. A checkpoint is written at regular intervals and at the end; --resume continues model and optimizer from an existing checkpoint with the same cache and settings. --limit is an intentionally small corpus for pipeline testing, not final quality. Use a new cache directory for a different corpus or preprocessing settings. The initial preview can run on CPU with --device cpu, but real training should use CUDA.

Generation uses the complete learned context and saves the unnormalized latent array beside the WAV and a JSON metadata sidecar. The optional --seconds for generation can trim but never extend a model's trained context. The mark command records a timestamp relative to the generated WAV, source latent file, and rating; it is not yet a playback UI or a reward model.

See RESEARCH.md for the audit, design rationale and experimental gates. No pretrained weight downloads or RTX 3090 training benchmarks have been performed in this repository migration yet.

## Provenance

Originally forked from https://github.com/acids-ircam/RAVE. Prior implementation examined at https://github.com/ballerburg9005/RAVE-Latent-Diffusion (Moisés Horta Valenzuela). The new prototype uses independent PyTorch code and the documented external SAME API. The original CC BY-NC 4.0 LICENSE is preserved; third-party codec code and weights have their own terms.
