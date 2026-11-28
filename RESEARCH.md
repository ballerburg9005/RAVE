# Research direction and removal audit

## Objective
Learn ASMR audio from long, unlabeled local recordings. Hypothesis: sequences of several related actions over 15–60 s and evolving spatial cues matter more than independent textures. This is not an established universal 3–12-step physiological mechanism. Test it.

## Why leave RAVE
RAVE's VAE is primarily an audio representation and low-latency resynthesis model, not a long-range event generator. Its original stereo synthesis does not imply binaural fidelity. Our old RAVE-Latent-Diffusion preprocess explicitly downmixes to mono, assumes 2048x compression, independently normalizes chunks, and ignores incomplete tail chunks. Generation re-normalizes latents rather than restoring the original scale; its training loop only backpropagates every accumulation boundary and its split leaks recordings across train/validation. It has a fixed large U-Net and no cheap preview budget. Do not transplant these scripts.

The archived RAVE fork contains Max/Pd/nn~ and ONNX/JIT export, streaming/cached convolutions, multiple gin model variants, real-time prior, adaptations, ambisonics, AFTER integration, dimension reduction, finetuning and uncompile tools, notebooks, documentation site and legacy tests. All are removed from the working tree, including the waveform training architecture: retaining it would perpetuate dependencies and configuration complexity. Reintroduce a narrowly scoped trainable codec only if frozen codecs fail the reconstruction gate.

## Candidate backend and temporal prior
SAME-S (May 2026), 44.1 kHz two-channel, 256-dimensional continuous latents at 4096x temporal compression, is a strong low-cost candidate. Its published phase-aware reconstruction and semantic regularization are relevant. 44100/4096 = 10.77 latent frames/s, about 162–646 frames for 15–60 s. One latent frame is not the same as one semantic event. We validate the actual stride/shape rather than trusting an example or old RAVE ratio. Full self-attention at these lengths is feasible for a modest model. A time-conditioned transformer predicts a rectified-flow velocity, with complete temporal attention, trained on contiguous windows. No text encoder or GAN is required for the first prior test. A single fixed-window model can generate novel sequences, but cannot guarantee meaningful action progression or words. If the first prior fails, compare multi-scale planning (slow 1–2 Hz pooled event state plus local latent detail), latent inpainting and a retrieval/transition baseline before scaling parameters.

Pretrained alternative: Stable Audio 3 Small-SFX base + LoRA as a separate control experiment. It may be biased toward short effects. A genuine stereo EnCodec backend or a small custom mid/side codec with phase-aware losses is another option. Do not assume a speech- or music-trained codec retains whisper texture, mouth noises, nearfield or interaural cues.

## Data
FFmpeg decodes video or audio directly to stereo float PCM. Reject mono and >2-channel by default; --allow-mono explicitly duplicates mono for an ablation. Do not independently normalize L/R or randomize channels, pitch, duration or crop loudness. Cache chronological 60-second-or-longer chunks, preserving source identity, offsets and codec metadata. Training/validation grouped by file, not chunks; near-duplicate source videos may still need deduplication. Stats estimated only from training files and inverted after generation. Sample random contiguous windows, never concatenate unrelated chunks for training. Hold out creators/sessions for serious evaluation.

YouTube compression: decoding to float does not recover lost detail. Start with minimally processed audio, preserve joint stereo, record source codec/rate, compare original and codec reconstruction, reject severe artifacts/clipping, and test an optional shared low-pass bandwidth restriction on heavily compressed sources. No blind denoising, compression, stereo widening, or artificial enhancement by default: whispers and rustles resemble noise. A separately validated restoration experiment could use paired clean audio and synthetically Opus/AAC-degraded copies (e.g. bandwidth/codec conditioning or a multi-resolution STFT plus inter-channel phase/coherence loss). Without clean targets there is no guarantee that any restoration represents the original. The present prototype does not implement restoration or automated artifact detection.

## Experimental ladder and stopping rules
1. Source vs frozen codec reconstruction, including whisper syllables, small transients, low volume and L/R movement. Check both subjective audio and interaural level/phase/correlation, spectra and quiet-event preservation. If not good enough, change codec before training.
2. Train on a tiny subset with a 15/30 s context for 100–1000 updates. Run a fixed seed, verify finite loss, sensible output, checkpoint resume, and no silence. Cap by wall clock.
3. Train same architecture on 60 s with 2–4 hours of source, compare 15/30/60 s priors and intact vs temporally shuffled training windows. Expand corpus only when output is promising. Target a first experiment under 30 min of prior training, then 1–4 hours; these are budgets, not measured throughput/quality promises.
4. Blind listen: originals, reconstruction, random source excerpt, transition-based shuffled source audio (not implemented yet), learned generation; compare stereo vs dual-mono and temporally reordered events matched in loudness. Track tingle onsets, duration, intensity, event coherence, perceived distance and novelty/memorization. Use source/creator-held-out examples. A reconstruction that sounds excellent does not validate the generative prior.
5. Feedback: collect time-aligned ratings plus generated latents, seed, model identifier, and exposure duration. Learn a small reward scorer on preceding 3–30 s context (compare negative/no-tingle windows, correct reaction lag and repeated-listening confounds), validate on held-out sessions, then try reranking whole samples, conditioning or bounded reward guidance. A scalar gain on latent dimensions is not a principled way to increase ASMR; avoid feedback collapse into repetitive loud cues. Current implementation only logs explicit marks, not unmarked negatives.

## References
- https://github.com/acids-ircam/RAVE/discussions/300 — real training failure modes and costs; user experience, not controlled evidence.
- https://github.com/moiseshorta/RAVE-Latent-Diffusion — concept of a latent diffusion prior.
- https://arxiv.org/abs/2605.18613 — SAME semantic-acoustic stereo codec.
- https://arxiv.org/abs/2605.17991 — Stable Audio 3.
- https://github.com/Stability-AI/stable-audio-3/blob/main/docs/workflows/autoencoder.md — codec API.
- https://pubmed.ncbi.nlm.nih.gov/29018601/ — sensory determinants, timing and spatial preferences.
- https://pubmed.ncbi.nlm.nih.gov/36285913/ — closeness and interaural acoustic measures.
- https://github.com/omeaningless/binaural-audio-generation — YT-ASMR dataset and visual-to-binaural work; future spatial research, not an unconditional ASMR generator.
