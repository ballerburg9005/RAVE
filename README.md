# ASMR Generator (experimental)

Offline self-supervised stereo ASMR generation, trained on local ASMR recordings. No DAW or realtime instrument. The original RAVE source is preserved at [archive/upstream-rave](https://github.com/ballerburg9005/RAVE/tree/archive/upstream-rave).

## Development policy

- First establish a tiny **12 kHz stereo RAVE-derived waveform codec**, trained on real ASMR. Reuse proven RAVE model/loss code where practical, not the realtime/export stack. New weights, not unnecessary architectural novelty.
- New long-context latent prior (15–60 s), trained on the same corpus. No old RAVE prior.
- No pretrained SAME-S or other general-purpose pretrained codec route; no spectrogram generation plus neural vocoder.
- RTX 3090: target a useful complete preview in **4–6 hours total**, not days. Benchmark on the actual GPU before committing the budget. Early audible outputs at 10–30 minutes; stop or resize if throughput or reconstruction is poor. This is a target, not verified performance.
- Keep a minimally changed RAVE-derived reference and compare one change at a time. Reuse data and latent caches across runs. Do not move to HQ until the preview has demonstrated meaningful progress.
- Scale to 24/48 kHz for acoustic fidelity, preserving stereo and source bandwidth. A 12 kHz preview cannot establish full-band ASMR efficacy.

## Current status

The custom trainable waveform codec and its integrated CLI are pending. The existing asmr.py and tests are a previous SAME-S-based prototype, **not an approved training route**. Do not install or run that codec; retain the independent prior code for adaptation only. No GPU throughput or audio quality claims have been verified.

See [RESEARCH.md](RESEARCH.md) for research requirements and experiment gates.

## Provenance

Originally forked from https://github.com/acids-ircam/RAVE. Prior implementation examined at https://github.com/ballerburg9005/RAVE-Latent-Diffusion. Original CC BY-NC 4.0 LICENSE preserved.
