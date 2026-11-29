# ASMR Generator

Offline, unsupervised generation of long stereo ASMR sessions from actual ASMR recordings. The goal is **ASMR effectiveness and convincing acoustic actions**, not generic audio generation, pleasant denoised sound, speech intelligibility alone, or maximum compression.

This is a new project using proven RAVE-derived waveform components and independently trained generative priors. The original RAVE is preserved on [archive/upstream-rave](https://github.com/ballerburg9005/RAVE/tree/archive/upstream-rave). No real-time music tooling is required.

## Read this first

- [RESEARCH.md](RESEARCH.md): canonical ASMR theory, firsthand observations, testable hypotheses, failure modes, experiment design and priorities.
- [TRAINING.md](TRAINING.md): complete technical manual, earlier experiments, model geometry, commands, checkpoint semantics and diagnostics. Earlier instructions are historical where marked.
- [RESEARCH-HISTORY.md](RESEARCH-HISTORY.md): previous detailed research notes and numerical evidence, retained for reproducibility.
- [AGENTS.md](AGENTS.md): engineering constraints, including single-line shell commands and fidelity-first policy.
- [Latest published training metrics](https://github.com/ballerburg9005/RAVE/blob/training-report/report.json): opt-in numeric snapshots; not live GPU status.

## What the model is trying to learn

The working hypothesis is that an ordered sequence of related sounds (often around six actions, roughly 3–12) establishes a receptive state. Priming can help imperfect sequences; a partially completed sequence can stall for 10–30 seconds. Sparse subsequent events can sustain the state for minutes. Tingling is an intermittent response, not the state itself. These are firsthand hypotheses, not established universal physiology.

The target audio includes deliberate physical gestures, quiet whispers, fine friction and crinkling, convincing spatial proximity, long pauses, and sparse sharp signed microtransients down to about 0.3 ms. It is not enough to generate shuffled fragments, alternating stereo panning, or realistic background noise. Some useful randomness is desirable, particularly for a separate artist-controlled texture-layer mode.

## Current implementation and experimental status

| Component | Status |
| --- | --- |
| RAVE-derived stereo waveform codec and HQ staged training | Implemented; reduced-rate fidelity remains inadequate for final ASMR |
| Flat 60-second flow/DiT prior | Implemented; 12 kHz experiments show some longer spatial/action structure but diffuse output |
| PCA scaffold + acoustic detail flow | Implemented; conditioning dependence does not prove action semantics |
| Autoregressive continuous event planner | Experimental implementation with causal six-minute history |
| Predictive nonlinear gesture tokenizer | Experimental representation; not yet a complete replacement generator |
| Native-rate fidelity-v2 objective | Implemented; controlled capacity baseline |
| Dual-rate microtransient codec (fidelity-v3) | Implemented, opt-in; isolated CPU tests, complete CUDA/perceptual verification still required |
| Multi-rate prior optimized for sparse microtransients | Research target |
| Listener reward and state-aware guidance | Feedback capture exists; learned reward/guidance remains research |

## Setup (Linux, RTX 3090)

Use an existing working CUDA PyTorch environment if possible. Install FFmpeg and ffprobe using the system package manager.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python asmr.py doctor --device cuda
```

Each shell command in this project is intentionally on one physical line, suitable for direct copy/paste.

Use recordings you have permission to process. Preserve the best available native audio stream rather than transcoding to MP3; decode directly to stereo float PCM. Do not apply generic denoising, automatic gain normalization or peak limiting as dataset preparation.

## Current next steps: native-rate fidelity gate

As of the 2026-11-29 experiment, finish the bounded fidelity-v2 baseline (do not change its objective mid-run). It is a diagnostic, not a production checkpoint. If the test cache does not already exist:

```sh
python asmr.py ingest ~/ASMR pcm48-test --rate 48000 --limit 6 --max-file-minutes 5
```

Then verify the new microtransient branch on the actual GPU:

```sh
git pull --ff-only
python preflight48.py pcm48-test runs/preflight48-micro --batch 2 --transient-dim 16 --transient-stride 64 --phase2
```

Compare on identical fixed examples:

```sh
python asmr.py capacity-test pcm48-test runs/capacity48-micro --transient-dim 16 --transient-stride 64 --minutes 180 --every 2000
```

If random excerpts do not contain the characteristic spikes, run a paired source-selected challenge:

```sh
python asmr.py capacity-test pcm48-test runs/capacity48-v2-challenge --transient-challenge --score-seconds 3 --minutes 60 --every 2000
python asmr.py capacity-test pcm48-test runs/capacity48-micro-challenge --transient-dim 16 --transient-stride 64 --transient-challenge --score-seconds 3 --minutes 60 --every 2000
```

Run GPU experiments separately. A passed preflight means execution works, not that the audio is good. Compare paired native WAVs, signed-event width/timing/amplitude, missing and spurious pulses, active frequency energy, stereo coherence and waveform/attack fidelity. Challenge clips are deliberately selected, not representative of natural event prevalence. No multi-day HQ training until the capacity and held-out gates are convincing. See [technical details](TRAINING.md#dual-rate-native-48-khz-microtransient-codec-opt-in-fidelity-v3).

## Reduced-rate sequence research

The existing frozen 12 kHz codec can still support inexpensive prior experiments. 12 kHz is a **development instrument**, not the final fidelity target. Reuse the exact frozen codec and cache; do not overwrite a checkpoint on which latent caches depend. The complete sequence, hierarchy, oracle and autoregressive commands are in [TRAINING.md](TRAINING.md).

```sh
python asmr.py generate runs/dit12.pt session.wav --codec runs/codec12-frozen.pt --seconds 360 --steps 64 --seed 20
mpv session.wav
```

This example requires the existing trained checkpoints. Compare multiple seeds and several minutes of listening, not just a one-minute preview. Use a consistent safe playback gain if peaks exceed full scale. The browser-only 48 kHz playback conversion is a listening convenience, not recovered audio bandwidth.

## Monitoring

```sh
tensorboard --logdir runs/tensorboard --port 6006
python training_report.py --publish --metrics-only
```

The numeric report is opt-in and does not publish weights or the full dataset. Public audio excerpts require a separate explicit opt-in and rights to publish them. See [telemetry and audio diagnostics](TRAINING.md#public-bounded-audio-diagnostics-opt-in).

## Development policy

Train new sound-generation weights on ASMR itself. Auxiliary pretrained models for diagnostics or loss research are permitted if validated; they are not the sound generator. Do not substitute a generic pretrained codec or mel/spectrogram vocoder for the waveform path. Use cheap reduced-rate experiments to avoid repeating expensive tests, but preserve a credible native 48 kHz path; do not force the 4–6 hour target through arbitrary learning-rate changes or weakened architecture. A final multi-day HQ run is acceptable after the gates pass. Do not sacrifice fidelity for legacy checkpoint compatibility.
