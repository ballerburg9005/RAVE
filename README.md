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

## Current implementation and experimental status (2026-12-01)

| Component | Status |
| --- | --- |
| Native 48 kHz stereo dual-rate convolutional codec | Full-corpus CUDA training completed; owner reports near-reference crispness on listened examples, with occasional localized defects. Not proven transparent. |
| Deterministic adversarial refinement | Implemented and tested on the full corpus; mostly texture/periodicity improvements, with some waveform-accuracy tradeoffs. |
| Flat 60-second flow/DiT prior | Earlier 12 kHz baseline; diffuse output, not the final fidelity target. |
| PCA scaffold + acoustic detail flow | Corrected native-rate model training successfully; recognizable acoustic activity, fidelity and continuity still limited. |
| Autoregressive continuous event planner | Implemented experimental hybrid with a causal long-history planner and conditional acoustic flow. |
| Predictive nonlinear gesture tokenizer | Experimental representation, not a complete generator. |
| Joint global-local multirate autoregressive transformer | Implemented, diffusion-free, continuous mixture-density prediction; small diagnostic tested, full-corpus generation not yet validated. |
| Explicit learned behavioral hierarchy (seconds to minutes) | Research direction; not an implemented capability of the global-local transformer. |
| Listener reward and state-aware guidance | Feedback capture exists; learned reward/guidance remains research. |

### Architecture in brief

The native-rate system is a **fidelity-first dual-rate residual convolutional audio autoencoder with hierarchical continuous latent generative priors**. Its codec has approximately 30.1 million parameters, a joint-stereo 16-band PQMF signal path, dilated residual convolutional blocks and a dedicated sample-domain microtransient residual renderer. It supports a variational posterior but the accepted experiment uses deterministic mean latents, with no KL optimization or injected decoder excitation.

| Representation | Dimensions | Rate / spacing |
| --- | ---: | --- |
| Structural latent | 128 | 46.875 Hz / 21.33 ms |
| Microtransient latent | 16 | 750 Hz / 1.33 ms |
| Packed frame | 384 | 46.875 Hz |
| PCA event scaffold (flow baseline) | 64 | 1.365 s per block |
| Flow context | 44 event blocks / 2816 packed frames | 60.07 s |

The fast latent rate does not limit individual reconstructed pulse widths to 1.33 ms. The waveform decoder learns within-frame morphology. The packed representation carries 18,000 scalar coordinates/s, 24 times the 12 kHz baseline's 750; this is coordinate count, not measured entropy or compressed bitrate.

```mermaid
flowchart TD
    X[Native stereo waveform] --> E[Dual-rate convolutional encoder]
    E --> S[Slow structure]
    E --> F[Fast transient latents]
    S --> D[Multiband slow decoder]
    S --> R[Sample-domain residual renderer]
    F --> R
    D --> Y[Summed stereo waveform]
    R --> Y
```

Two distinct native-rate prior approaches are being evaluated:

- **Working flow baseline:** PCA coarse scaffold plus full-resolution conditional rectified-flow transformer over the orthogonal residual. Generate long sessions by overlapping known-prefix continuation. The corrected detail head uses patch 1 / width 512, avoiding a fixed rank-deficient velocity subspace at packed dimension 384.
- **Experimental non-diffusion prior:** a global causal transformer predicts slow vectors and conditions a local causal transformer that sequentially samples the sixteen fast subframes per slow frame. The sampled packed frame returns to global history. Both levels are trained jointly using continuous Gaussian-mixture likelihood. No discrete tokenization or iterative flow solver. A separate learned behavior-level planner is still a research direction.

The hybrid autoregressive event planner with conditional flow is a third, separate path, not the same as the joint diffusion-free transformer. See [TRAINING.md](TRAINING.md#native-48-khz-current-workflow-december-2026) and [RESEARCH.md](RESEARCH.md#11-native-rate-findings-and-next-research-questions-december-2026).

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

## Current workflow: native-rate codec and prior

The current corpus contains 63.48 hours of audio in 1,963 chronological cache chunks from 150 recordings (128 training, 22 held out). The latest reconstruction run continued the selected full-corpus codec for nine hours without the experimental grid penalty. It reached 102,192 additional updates; held-out objective 2.531, fixed-panel waveform SNR 7.620 dB and fine-structure correlation 0.9012. Subsequent deterministic GAN refinement improved some spectral and periodic-artifact measures but did not consistently improve waveform accuracy.

The current frozen experiment is `runs/codec48-v2-frozen.pt`, prepared cache `lat48-v2`, prior `runs/hier48-v2.pt`. Reuse these exact files, not similarly named old checkpoints. These are local paths from the research workstation, not weights distributed with the repository.

```sh
df -h .
python hierarchical_prior.py generate runs/hier48-v2.pt hier48-v2-listen.wav --codec runs/codec48-v2-frozen.pt --seconds 300 --steps 64 --seed 20
mpv hier48-v2-listen.wav
```

At the 180,000-step snapshot, the detail validation loss was 0.4344 (0.4616 after the initial 45 minutes). The owner hears improving acoustic activity but generation remains substantially less faithful than codec-only reconstruction. The ongoing five-hour flow experiment is a baseline, not a commitment to train diffusion for days. The next priority is a bounded full-corpus global-local autoregressive comparison before allocating a multi-day prior budget.

For new training, checkpoint selection, exact commands, safe resume and disk requirements, use the [current workflow](TRAINING.md#native-48-khz-current-workflow-december-2026). Earlier capacity/preflight and 12 kHz experiments are historical controls, not required steps to repeat for the current checkpoint.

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
