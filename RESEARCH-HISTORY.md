# Historical research and removal audit

**Historical record:** earlier decisions and numerical observations are retained below. The consolidated, current owner requirements and research hypotheses are in [RESEARCH.md](RESEARCH.md). Some implementation-status statements and fixed time allocations below were superseded by later experiments; see [TRAINING.md](TRAINING.md) for the technical progression and [README.md](README.md) for the current workflow.

## Objective
Learn ASMR audio from long, unlabeled local recordings. Hypothesis: sequences of several related actions over 15–60 s and evolving spatial cues matter more than independent textures. This is not an established universal 3–12-step physiological mechanism. Test it.

## Two-timescale ASMR hypothesis: initiation and maintenance (2026-11-28)

The user distinguishes an initiation sequence (roughly six related steps, variable and not necessarily six discrete acoustic events) which increases the listener's receptivity, from a maintenance phase in which much sparser cues can sustain the receptive state for minutes. A tingle is an observable response, not necessarily the beginning or end of this latent mental state. The earlier 15–60 s context describes a local triggering sequence / feedback attribution horizon, NOT the desired session length or an upper bound on state persistence. The user explicitly confirmed that the schematic (dense initiation, persistent receptive state, sparse reinforcing events and intermittent tingles over minutes) matches their personal experience. This is a working hypothesis, not a demonstrated physiological mechanism or universal duration.

**Design implications:** retain the existing 15/30/60 s prior as the inexpensive local acoustic/event model. Do not simply concatenate independent 60 s samples, increase trigger density, or assume continuously intense audio is desirable. Preserve authentic pauses, quiet background and sparse transitions, and keep chronological recording identity and offsets. After the local model passes the 12 kHz gate, test multi-minute continuity via prefix-conditioned latent inpainting or overlapping continuation, with a low-rate session-level state/planner (e.g. pooled latent features every 1–5 s; context 3–10 minutes) conditioning the local prior. Learn this state from intact chronological sequences without requiring labels, but do not claim it directly measures a listener's physiological state. A coarse planner can model sparse temporal structure at far lower cost than full attention over waveform or all high-rate latent frames. Compare against independent chunks and source-audio baselines, controlling loudness and trigger density. Long recordings/chunks must stay in the same train/validation partition. Current 120-second PCM and latent chunks retain source identity and offsets but the current prior does not learn across them; future dataset windows must explicitly stitch only adjacent same-source chunks or store longer chronological sequences. Do not enlarge the waveform autoencoder's receptive field merely to represent listener state.

**Listener feedback:** record distinct timestamped events: tingle onset/intensity, receptive-state onset (optional subjective marker), receptive-state end/loss, and session exposure including playback position, pause/seek and unmarked intervals. A tingle button indicates a local positive event; do not turn unmarked intervals into negatives or treat quiet maintenance as failure. Start with optional toggle for receptive state (on/off) and separate tingle button, with minimal interruption to listening. Model local trigger reward separately from onset/maintenance/loss (e.g. a recurrent or state-space hazard/survival model with reaction-lag uncertainty, time since initiation and time since last event). Use session-held-out comparisons, sparse-vs-dense cues, intact vs reordered initiation and persistence duration; optimize a balance of initiation probability, maintenance duration and tingle events rather than maximizing instantaneous tingle count. Do not assume that absence of a tingle means absence of receptivity. Current mark CLI records only local ratings; session state, exposure logging, continuation and reward models are not implemented. No additional multi-day training is authorized by this hypothesis; first complete the existing budgeted baseline.

## Why leave RAVE
RAVE's VAE is primarily an audio representation and low-latency resynthesis model, not a long-range event generator. Its original stereo synthesis does not imply binaural fidelity. Our old RAVE-Latent-Diffusion preprocess explicitly downmixes to mono, assumes 2048x compression, independently normalizes chunks, and ignores incomplete tail chunks. Generation re-normalizes latents rather than restoring the original scale; its training loop only backpropagates every accumulation boundary and its split leaks recordings across train/validation. It has a fixed large U-Net and no cheap preview budget. Do not transplant these scripts.

The archived RAVE fork contains Max/Pd/nn~ and ONNX/JIT export, streaming/cached convolutions, multiple gin model variants, real-time prior, adaptations, ambisonics, AFTER integration, dimension reduction, finetuning and uncompile tools, notebooks, documentation site and legacy tests. All are removed from the working tree, including the waveform training architecture: retaining it would perpetuate dependencies and configuration complexity. This was a working-tree simplification, not evidence that RAVE is inferior as a waveform model. A new ASMR-trained codec is mandatory. Reuse proven RAVE codec components selectively (subband processing, convolutional encoder/decoder, multiscale losses), or use a comparably established codec architecture if evidence favors it. New ASMR-trained weights are mandatory, not an entirely novel architecture. Do not restore the old runtime. Compare against a small RAVE-derived baseline before introducing novel architecture.

## Approved architecture and excluded alternatives

Use RAVE-derived waveform model components with new ASMR-specific weights, and an independent new long-context latent prior. Preserve a minimally modified RAVE-derived reference implementation and change one architectural factor at a time. Prefer established alternatives only if a concrete deficiency is demonstrated and a cheap controlled comparison is possible. No pretrained SAME-S / generic pretrained codec path, no Stable Audio LoRA path, and no spectrogram generation plus neural vocoder. The previous SAME-S prototype has now been replaced by an offline RAVE-derived trainable waveform codec and the independent rectified-flow prior.

## Compute budget and stop rules

Target a complete 12 kHz stereo preview (codec, latent caching, prior, generated samples) in 4–6 hours on RTX 3090, not multiple days. Proposed allocation: 15–30 min setup/data and measured throughput, 2.5–3.5 h codec, 15–30 min caching, 1–1.5 h prior, 15–30 min evaluation (adjust to remain within 6 hours). No timing is verified yet. Initial reconstruction output after 10–30 minutes; measure steps/sec after warmup, GPU memory, batch size, audio-seconds/sec, and checkpoint overhead. Estimate remaining time from measured throughput; hard time limits and resumable checkpoints. If a model cannot produce recognizable held-out reconstructions or is too slow, stop before training the prior and reduce capacity/crop size or revert to the reference. Do not require HQ fidelity at 12 kHz; compare against the original downsampled to 12 kHz. Compare future HQ against a RAVE reference at matched rate, stereo and compute; no claim of parity before listening and metrics. No multi-day speculative experiment without a separate explicit decision.

## ASMR-specific codec and prior (baseline implemented; HQ research pending)

User observation: some microphone capsules are much more effective for ASMR than others. High-frequency sensitivity, noise floor, transient response, polar pattern and phase response are possible contributors; this does not establish a specific frequency threshold or an ultrasonic mechanism. Preserve broadband aperiodic components of whispered speech, mouth noises, brushing and rustling rather than treating them as generic noise. Neither conventional TTS nor a generic pretrained audio codec can substitute for a test of ASMR generation. Train both new models on actual unlabeled ASMR audio.

- **HQ codec:** joint stereo waveform at 48 kHz (retain native sources, including 44.1 kHz); no arbitrary low-pass, mel cutoff, denoising, independent channel normalization or silence removal. Study RAVE's multiscale convolutions and subband design; consider a perfect-reconstruction polyphase filterbank or measured PQMF, invertible mid/side, and a conditioned high-band residual decoder. The baseline is a continuous RAVE-style variational autoencoder with mild KL warm-up; test deterministic ablation or GAN refinement only after reconstruction quality is established. Compare bottleneck rates of 25/50/100 Hz and sufficient latent capacity; don't prioritize extreme compression over fidelity. Stochastic high-band output must be conditioned on acoustic events and stereo state, not independent hiss.
- **Losses:** waveform and multi-resolution linear/log STFT, balanced spectral bands (0–2, 2–5, 5–10, 10–16, 16–22 kHz where supported), high-band envelope and transient preservation, mid/side and interaural level differences, complex cross-spectrum/phase coherence with energy masks near silence. No indiscriminate treble boost. Assess bandwise error, whisper intelligibility, quiet-event preservation, and subjective ASMR response on held-out recordings.
- **Preview:** same architectural family with drastically reduced width/depth, short waveform crops, small corpus, 100–1000 updates and strict time cap. Start at 12 kHz stereo for the ultra-fast preview (6 kHz Nyquist), then 24 kHz intermediate and 48 kHz HQ. Use anti-aliased resampling, preserve original stereo and source files, and keep latent time rate/context comparable across tiers where practical. 12 kHz has one quarter the waveform samples of 48 kHz; actual speedup depends on architecture, memory, spectral losses, latent rate and hardware. Combine reduced rate with small width/depth and short crops for a target 10x cost reduction; benchmark rather than promise it. Low-rate runs test recognizable sounds, speech fragments, temporal sequence learning and end-to-end engineering, not full-band ASMR efficacy. BF16 where safe, FP32 spectral losses. Track time, throughput, peak VRAM and energy if available on RTX 3090. Target initial audible reconstructions within 10–30 minutes and a complete preview within 4–6 hours, not a guaranteed quality/throughput result. Scale width/depth and training time for HQ.
- **New prior:** the independent flow-matching transformer already written in asmr.py is not the old RAVE prior. The prior reads codec geometry from the cache and trains from scratch on new ASMR latents. For higher frame rates, use hierarchical or patch-based attention with slow 1–2 Hz planning plus local latent detail, covering 15–60+ seconds. Compare intact vs temporally shuffled windows and a source-audio retrieval/transition baseline at matched acoustic quality. Nominal context length does not prove actual long-range learning.
- **Source compression:** preserve original audio files, profile bandwidth/cutoffs, clipping, noise floor and stereo coherence. Prioritize cleaner recordings for HQ; do not force all to the lowest common bandwidth. Use source-bandwidth masks and synthetic Opus/AAC degradation of cleaner ASMR audio for restoration experiments. Missing detail cannot be recovered as ground truth. Do not indiscriminately suppress whisper-like noise.
- **Acoustic hypothesis test:** compare level-matched full-band originals against low-pass variants (5/8/12/16 kHz, for example), preserve stereo, randomize blind listening, compare different capsules on matched performances if available. Capsule differences may be caused by properties other than high frequencies. A useful codec must preserve the ASMR response of actual held-out recordings as well as objective fidelity; only then evaluate the generative prior. A failed generic codec, generic TTS whisper or low reconstruction loss alone proves nothing about the multi-step hypothesis.

Evidence: https://pubmed.ncbi.nlm.nih.gov/36285913/ (proximity/interaural acoustics); https://pmc.ncbi.nlm.nih.gov/articles/PMC11444235/ (time-varying spectral envelopes predict tingling; lower energy around 5 kHz in a preceding window was associated with stronger tingling, not a universal more-treble rule); https://pmc.ncbi.nlm.nih.gov/articles/PMC12592056/ (proximity hypothesis and high-frequency head-shadow cues). Motivation for preserving spectral/spatial structure, not proof of the capsule hypothesis.

## Data
FFmpeg decodes video or audio directly to stereo float PCM. Reject mono and >2-channel by default; --allow-mono explicitly duplicates mono for an ablation. Do not independently normalize L/R or randomize channels, pitch, duration or crop loudness. Cache chronological 60-second-or-longer chunks, preserving source identity, offsets and codec metadata. Training/validation grouped by file, not chunks; near-duplicate source videos may still need deduplication. Stats estimated only from training files and inverted after generation. Sample random contiguous windows, never concatenate unrelated chunks for training. Hold out creators/sessions for serious evaluation.

YouTube compression: decoding to float does not recover lost detail. Start with minimally processed audio, preserve joint stereo, record source codec/rate, compare original and codec reconstruction, reject severe artifacts/clipping, and test an optional shared low-pass bandwidth restriction on heavily compressed sources. No blind denoising, compression, stereo widening, or artificial enhancement by default: whispers and rustles resemble noise. A separately validated restoration experiment could use paired clean audio and synthetically Opus/AAC-degraded copies (e.g. bandwidth/codec conditioning or a multi-resolution STFT plus inter-channel phase/coherence loss). Without clean targets there is no guarantee that any restoration represents the original. The present prototype does not implement restoration or automated artifact detection.

## Experimental ladder and stopping rules
1. Train a tiny proven-architecture ASMR-specific codec at 12 kHz on short stereo crops; compare originals and reconstruction including whispers, transients, high-band texture and L/R movement. Improve the codec before training the prior if it fails. 
2. Train on a tiny subset with a 15/30 s context for 100–1000 updates. Run a fixed seed, verify finite loss, sensible output, checkpoint resume, and no silence. Cap by wall clock.
3. Train same architecture on 60 s with 2–4 hours of source, compare 15/30/60 s priors and intact vs temporally shuffled training windows. Expand corpus only when output is promising. Fit the first prior experiment inside the 4–6 hour total budget; these are budgets, not measured throughput/quality promises.
4. Blind listen: originals, reconstruction, random source excerpt, transition-based shuffled source audio (not implemented yet), learned generation; compare stereo vs dual-mono and temporally reordered events matched in loudness. Track tingle onsets, duration, intensity, event coherence, perceived distance and novelty/memorization. Use source/creator-held-out examples. A reconstruction that sounds excellent does not validate the generative prior.
5. Feedback: collect time-aligned ratings plus generated latents, seed, model identifier, and exposure duration. Learn a small reward scorer on preceding 3–30 s context (compare negative/no-tingle windows, correct reaction lag and repeated-listening confounds), validate on held-out sessions, then try reranking whole samples, conditioning or bounded reward guidance. A scalar gain on latent dimensions is not a principled way to increase ASMR; avoid feedback collapse into repetitive loud cues. Current implementation only logs explicit marks, not unmarked negatives.

## References
- https://github.com/acids-ircam/RAVE/discussions/300 — real training failure modes and costs; user experience, not controlled evidence.
- https://github.com/moiseshorta/RAVE-Latent-Diffusion — concept of a latent diffusion prior.
- https://pubmed.ncbi.nlm.nih.gov/29018601/ — sensory determinants, timing and spatial preferences.
- https://pubmed.ncbi.nlm.nih.gov/36285913/ — closeness and interaural acoustic measures.
- https://github.com/omeaningless/binaural-audio-generation — YT-ASMR dataset and visual-to-binaural work; future spatial research, not an unconditional ASMR generator.

## Implemented compression mitigation experiment

Ingest profiles spectral rolloff, band energy, stereo correlation, level differences, RMS and clipping at the target rate. The optional paired Opus augmentation uses FFmpeg/libopus round trips with Ogg pre-skip/end trim and exact-length validation. Degraded PCM is cached separately. The same autoencoder reconstructs original PCM from degraded input for a configurable fraction of crops; originals and validation are unchanged. This is robustness to additional compression, not restoration of information already lost. Compare with an unaugmented baseline, especially high-frequency whisper/noise and spatial cues. MP3/AAC-specific restoration, genuinely clean references and bandwidth-aware objectives remain future work.

## Prior audit: established methods, empirical gates (2026-11-28)

- RAVE's original WaveNet-like quantized next-step prior is a useful inexpensive alternative, but is optimized for local trajectories; PCA reduction discards or randomizes dimensions, undesirable until we know which dimensions carry stereo and whisper cues. RAVE docs: https://acids-rave.readthedocs.io/en/latest/tutorials/06_prior/ . AFTER trains a latent diffusion model with separate local structure and global timbre. Its current v2 codec is spectral and its default preprocessing mono; neither should be silently imported. Its rectified-flow prior and structure/timbre decomposition are relevant: https://github.com/acids-ircam/AFTER and https://arxiv.org/abs/2408.00196 .
- Stable Audio long-form work uses a 21.5 Hz continuous latent rate, close to our 23.4375 Hz, with a much larger data/compute budget. https://arxiv.org/abs/2404.10301 ; https://proceedings.mlr.press/v235/evans24a.html . This supports the representation choice, not the claim that 37 recordings are enough to reproduce general long-form generation. TangoFlux demonstrates flow matching in audio VAE latents: https://github.com/declare-lab/TangoFlux . Flow matching objective reference https://arxiv.org/abs/2210.02747 .
- Our current linear path is x_t=(1-t)x+t*noise, v=noise-x; sampling starts t=1 and subtracts v dt. This is mathematically consistent conditional flow matching (no reflow training). Clean prefix is clamped during training and sampling; velocity loss only on unknown positions. EMA added; fixed-time held-out velocity error and analytic Gaussian reference at four noise levels, correct vs reversed prefix ablation, latent temporal autocorrelation and Heun integration now implemented. Uniform time sampling is the reference, mixed logit-normal optional. A low loss near t=1 is not evidence of temporal generation: the noise is mostly visible and target includes that noise. Compare across times and inspect generated sequences. A Gaussian baseline is a reference for independent whitened marginals, not a universal lower bound. See https://arxiv.org/abs/2412.06264 and https://openreview.net/forum?id=FPnUhsQJ5B .
- Do not jump straight to five-minute hierarchy. Gate 1: codec fidelity on held-out long clips. Gate 2: 60s prior surpasses Gaussian reference at several noise levels, uses correct prefix better than disrupted prefix (not necessarily all times), and matches latent temporal statistics; listen to at least four seeds. Gate 3: compare 15s vs 60s and longer sequences at matched compute. Gate 4: a slow planner trained across original same-source chunks, conditioning a frozen or jointly fine-tuned local prior; compare against independent chunks and prefix-only continuation. Long-form continuity alone cannot validate user-specific receptivity. Current chunks have boundary padding and small sub-hop truncations; don't concatenate them pretending to have a sample-aligned single encode. A future planner can pool chronological chunks and explicitly track gaps. No more complex planner until the baseline passes.

## HQ and source artifacts: separate experiments

The original RAVE paper (https://arxiv.org/abs/2111.05011) uses two stages: representation learning, then adversarial decoder refinement with the encoder frozen and feature matching. This is the preferred HQ direction, not indiscriminately adding high-frequency hiss. The current 24/48 kHz model is only a higher-rate baseline; tests cover tensor shapes and gradients, not perceptual fidelity. The paired degradation experiment now supports Opus, MP3 and AAC. Use a seekable MP3/M4A container for encoder priming metadata (https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/mp3enc.c); verify alignment before paired training. Original targets must be cleaner than the corrupted inputs, and originally lost details are not supervised ground truth. No automatic restoration claim.

An experimental second-stage implementation now freezes encoder and PQMF, trains three joint-stereo waveform critics at downsampled scales with hinge loss, and combines reconstruction, adversarial and discriminator feature-matching losses for decoder refinement. The critic is a compact new implementation of the RAVE two-phase principle, not a reproduction of all original RAVE discriminators or noise branch. Validate on held-out excerpts before accepting any refinement. No learned HQ weights are supplied.

## 2026-11-28 — Reduced-rate experimental shortcuts and full-quality training policy

This section supersedes earlier fixed time allocations and strict preview time caps. The 4–6 hour goal was an economical end-to-end reduced-bandwidth experiment, not a convergence deadline. Do not alter learning rates, loss weights, compression, capacity, or stage boundaries merely to meet a wall-clock target.

### Deliberately shortened representation training

The current 12 kHz run uses the intended HQ architecture at reduced sample rate, with 64 latent dimensions and 23.4375 latent frames/s. After the initial input-independent collapse, the scaled signal path and deterministic bootstrap produced a healthy representation. The bootstrap was stopped at 64,834 updates; the stochastic stage adds a 10,000-update noise and KL ramp. At 13,004 stochastic updates the held-out objective was 1.351 versus 1.361 at bootstrap completion, fixed-panel envelope correlation 0.982 versus 0.979, local ILD error 1.46 versus 1.55 dB, fine-structure correlation 0.417 versus 0.415. The posterior std was near its clamp floor, and the filtered-noise contribution was negligible in the audited excerpt. This is not proof of converged representation learning.

The proposed adversarial transition after roughly 100k combined updates is explicitly an experimental shortcut to test the whole pipeline, not a recommendation for final 48 kHz training. Original RAVE uses substantially longer first-phase training in standard configurations. A 500k-update or longer first-phase run may improve representation, quiet whisper detail, transient morphology, stereo phase, high-band texture, and downstream prior learnability; it may also alter the optimal latent geometry, noise behavior, and adversarial results. Neither success nor failure of early adversarial refinement establishes the result at full convergence. Preserve bootstrap, stochastic and refinement checkpoints independently. Revisit longer first-phase training for native 24/48 kHz, using actual held-out progress, latent health and perceptual evidence; never infer an optimal stage length from elapsed hours alone. Do not require phase-one audio to already sound polished; adversarial refinement is specifically intended to recover perceptual texture.

### Domain-restricted corpus advantage and limits

Current corpus: 37 ASMR recordings, approximately 16.38 hours, 31 training and six held-out sources. The user considers the source material acoustically relatively homogeneous (quiet close-mic/binaural ASMR, whispering, touching, brushing and related triggers) and can plausibly expand the HQ corpus to approximately 100 hours of the same target domain. This is a useful risk-reduction hypothesis: the model does not need to represent unrelated music, breakcore, loud instruments or the full distribution of general audio. Restricted acoustic diversity can reduce the required representational capacity and sample complexity, and may make the existing corpus sufficient for a usable domain-specific model. It is not a guarantee of generalization, convergence, realistic whispering, spatial fidelity or long-range generation. Domain restriction is a deliberate strength, not a reason to indiscriminately mix unrelated audio into the training set.

For HQ expansion, prioritize genuinely distinct recordings and sessions, native bandwidth, microphone quality, stereo fidelity, low-level textures and multiple examples of target trigger types and transitions. Preserve enough within-domain variation to learn sequences without memorizing particular performances. Hold out complete sources and, where known, creators/microphone setups; deduplicate near-identical uploads and profile effective bandwidth and lossy artifacts. One hundred hours of repetitive or heavily filtered copies need not outperform a smaller cleaner diverse-in-domain corpus. Keep the current 16-hour corpus and split as a reproducible baseline. Test native 48 kHz separately: similar source acoustics do not eliminate the additional bandwidth and fine-structure demands. The eventual goal remains ASMR effectiveness, not generic audio versatility or an arbitrary training-step count.


## Review follow-up — controlled long-history evaluation and native-rate capacity

The original whole-prefix reversal remains a legacy diagnostic only; it confounds older history with immediate continuity. New history validation uses patch-aligned contiguous approximately two-second blocks from the same window, shuffles only older blocks, and protects at least the final two seconds of the prefix. Same target, suffix, noise and mask; score complete 0–2, 2–5 and 5–15 second future bins separately at t=.90, .99 and 1.00. The last removes target leakage from the noisy suffix. Training logs source-balanced fixed-window means under history_validation; evaluate-prior adds 5/10/15-second protected-context ablations and per-source results, with two fixed windows per eligible held-out source by default. Too-short contexts omit inapplicable comparisons. Matched-seed actual continuations from intact versus disrupted older history are exported with the same displayed reference prefix; suffix differences measure sensitivity, not correctness or ASMR efficacy. Artificial shuffle joins remain a confound; seek evidence across source, horizon, protected duration and multiple generation seeds, not a single scalar. Blocks are time-based, not annotated semantic actions. A positive gain does not prove tingle induction.

Fresh HQ latent caches record codec architecture; fresh HQ prior training defaults to DiT, consistent with doctor. Existing caches without metadata can infer architecture from the exact codec or explicitly use --prior-arch dit. Resume retains the saved architecture. No codec-training behavior is changed.

Before multi-day native-rate training, perform a separate small training-set overfit experiment on a handful of known whisper/brush/touch excerpts at native 48 kHz, using the same HQ geometry, loss and paired-channel gain handling. At 23.4375 latent frames/s and width 64, dimensional compression increases from 16:1 stereo at 12 kHz to 64:1 at 48 kHz. Compare at fixed examples and comparable optimizer progress with 64 vs 128 latent dimensions and, if needed, higher latent frame rate; compare noise-off and noise-on results, band energy/coherence, quiet-event detail, and perceptual quality against the native-rate originals. Do not infer generalization from overfit success or capacity failure merely from a short undertrained run. Preserve the held-out corpus separately. This is a planned diagnostic, not a completed experiment or a reason to interrupt the current 12 kHz run.

## 2026-11-29 — HQ fidelity-first policy after reduced-rate adversarial experiment

User listening assessment after approximately 490k refinement updates: audio is plausible and non-offensive without the ground truth, but exhibits an unusual smooth, lossy-compression-like character even against the 12 kHz original; substantially more refinement did not perceptually cure it. Published fixed-panel means improved only gradually from 200–300k to 400–488k (fine correlation .522 to .566, SNR 2.40 to 2.70 dB, spectral error ~3.2 dB); attenuation and transient loss remain. This is an experimental codec suitable for local sequence/prior development, not a demonstrated ASMR-quality codec.

User requirement for the next codec: prioritize fine-grained acoustic fidelity, especially broadband high-frequency texture and short crinkles, scratches, rustles, and impulses, over efficiency or compression. Do not silently reduce capacity or temporal resolution, or substitute cheaper architectural or objective components, merely to accelerate training. Investigate increasing capacity beyond standard RAVE where justified; do not assume RAVE itself is an upper bound. Preserve independent experimental checkpoints. No arbitrary step deadline or LR manipulation.

Reference the archived RAVE v2 configuration (width 96, latent width 128, full residual strength, transposed convolution, 16 PQMF bands, relative squared and logarithmic spectral distances, substantially wider critics, longer phase one). Compare carefully against the current width 48/latent 64, residual scaling .2, resize-convolution, custom losses and compact critics. Candidate HQ geometries: base width 96–128, latent dimensions 128–256, and latent rates 46.875 or 93.75 Hz in addition to 23.4375 Hz. These are candidates, not an instruction to blindly combine all maxima; measure memory, valid receptive field, overfit capacity and held-out fidelity on the RTX 3090. Current latent frame spacing is 42.67 ms; it is not an absolute limit on transient duration, but a higher latent rate could improve event-specific information. Test original learned transposed upsampling versus resize convolution and original or trainable residual scales, stable initialization, stronger critics, and a faithful RAVE spectral-loss reference with stereo-aware additions evaluated separately. RAVE v2's noise module is optional; retain and test our correlated noise branch rather than assume it was enabled upstream. Neither indiscriminate treble boosts nor larger models alone establish fidelity.

Before full training, use native-rate known excerpts, matched loudness and short-event diagnostics to distinguish representational limits (latent oracle, width/rate ablations) from decoder/objective limits (fixed encoder and alternative decoder/loss). Specifically assess peak attenuation, attack shape, subband temporal envelopes, texture statistics and stereo coherence on quiet crinkles/whispers, not only mean spectral loss or waveform SNR. Require perceptual comparison with originals at the same rate. Keep the eventual ASMR prior independent of codec architecture: regenerate latents and train new weights when encoder changes; express conditioning lengths, patch duration, receptive fields and validation horizons in physical time rather than assume current frame rate. A negative perceptual ASMR result at 12 kHz cannot falsify the temporal hypothesis if the codec loses triggering cues. The current 12 kHz checkpoint is approved for preliminary sequence experiments, not for final perceptual conclusions. No manual microphone labels required.


## 2026-11-30 to 2026-12-01: full-corpus native-rate transition

This is a dated snapshot, not a claim that the latest remote report is
still at these steps. Numeric sources are the named files on the
[training-report branch](https://github.com/ballerburg9005/RAVE/tree/training-report).
The owner's listening observations are recorded separately from measured
statistics. No independent reviewer listened to the private WAVs.

### Reconstruction and refinement

The native 48 kHz full-corpus model used 150 independent recordings
(128 train, 22 held out), 128 slow dimensions at 46.875 Hz and 16 fast
dimensions at 750 Hz, width 96, depth 3, fidelity-v3 and deterministic
operation. The initial money run selected step 101953 after about ten
hours. The phase-weight-2, grid-on/off forks used a common parent and
fresh optimizers. After 1500 updates:

| Metric | Grid off | Grid on |
| --- | ---: | ---: |
| Held-out cohort objective | 2.7894 | 2.8160 |
| Waveform SNR (dB) | 6.8676 | 6.8096 |
| Fine-structure correlation | 0.8832 | 0.8815 |
| Spectral log error (dB) | 3.3396 | 3.2298 |
| Local ILD error (dB) | 0.3653 | 0.3343 |
| Excess grid modulation (dB) | 2.2368 | 0.6975 |

The owner heard no convincing difference. Grid-off was selected to
avoid imposing a periodicity penalty on potentially genuine sharp
events; the grid-on run demonstrably lowered the target statistic.
No general conclusion that the grid penalty is harmful.

The nine-hour continuation of the grid-off fork finished step 102192
(about 204k reconstruction updates including the original parent).
The held-out objective was 2.5312, fixed-panel SNR 7.6203 dB,
fine-structure correlation 0.9012, spectral error 2.6942 dB, local
RMS error 0.3041 dB, ILD error 0.2920 dB and excess grid modulation
1.3909 dB. The owner reported that reconstruction was very clear
except for occasional localized imperfections.

Second GAN run, `run-money48-v2-gan.json`, using the above checkpoint,
frozen encoder, full 13 critics, width 96, batch 1, 6 s input,
phase weight 2, grid 0, LR 5e-5, feature matching 10, adversarial 1,
warmup 200, D every 4:

| GAN step | SNR (dB) | Spectral error (dB) | Fine correlation | Excess grid modulation (dB) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7.6203 | 2.6942 | .90116 | 1.3909 |
| 4000 | 7.7454 | 2.6034 | .90400 | 1.0663 |
| 12000 | 7.6883 | 2.6654 | .90238 | .9666 |
| 20000 | 7.5669 | 2.2619 | .89939 | .8298 |
| 28000 | 7.4543 | 2.3978 | .89706 | .6271 |
| 32931 | 7.5088 | 2.4731 | .89763 | .8510 |

Step 32931 is a published intermediate snapshot, not the exact final
frozen GAN checkpoint. Improvement is mixed, with reduced periodic
texture and spectral error but later waveform-accuracy regression.
One aligned audit excerpt continued to show very weak signed
correlation above 12 kHz and approximately 6–7 dB energy deficit
in the 12–16 kHz band. Do not conflate perceived crispness with
sample-exact high-band reproduction, or generalize one audit clip
to all recordings. Owner's later near-reference quality description
was the reason to stop refinement and investigate generative quality.

### Rank correction in the 48 kHz flow hierarchy

The initial native-rate packed-flow trial inherited detail patch 4
and hidden width 256. Output dimension was 1536, and the fixed
linear velocity head restricted updates to a low-rank subspace
(even accounting for the residual projection and affine bias).
The owner heard overwhelming radio-like static. The architectural
rank defect was corrected in commit
[fa7cdde](https://github.com/ballerburg9005/RAVE/commit/fa7cdde61f3ba27bf3f71893927d7f88f6571a28):
patch 1, width 512, 384-dimensional output. This removes the forced
rank defect, not all possible learned or numerical bottlenecks.

The first corrected run (35,911 updates, about 45 minutes including
a resumed full-disk interruption) used the older GAN codec.
The second used the new GAN codec, re-encoded the full 63.48 hours
into 1963 chunks, and retrained from scratch. Both corrected priors
have 51,852,736 trainable parameters, eight layers per branch,
44 coarse event tokens and 2816 detail positions per 60.07 s window.

| Report | Step | Coarse val | Detail val | Reversed-guide val | Guide benefit | Generated / reference normalized latent std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hier48-fixed | 35911 | .34418 | .43996 | .48589 | 9.45% | .56039 / .88110 |
| hier48-v2 | 37133 | .33907 | .46165 | .50882 | 9.27% | .55147 / .89091 |
| hier48-v2 | 180000 | .33122 | .43443 | .48379 | 10.20% | .60198 / .89091 |

Guide benefit = (reversed-guide loss - intact-guide loss) /
reversed-guide loss. This is an ablation of conditioning dependence,
not evidence of semantic or behavioral planning. Comparisons
between the two codecs are descriptive: their normalized latent
distributions are not identical. The latter v2 continuation shows
within-representation improvement. At 180k, the detail objective
was about 5.9% lower than at 37k; coarse progress was smaller.
Generated variability remained below the held-out reference on
the logged sample. These latent statistics use a fixed preview
seed and do not measure acoustic event density or entropy directly.
Variability fluctuates with checkpoint; e.g. at 169163 generated
std was .67863, at 180000 .60198. Do not force it to match a target
by simple latent rescaling.

The first corrected model sounded comparatively calm but
underactive and narrow in trigger range. The new version at 45
minutes was clearer and more active, but jumpier; by roughly
four hours the owner reported further improvements. Source
recordings reportedly contain much more constant subtle activity
than earlier outputs. The five-hour baseline was still in progress
at the 180k snapshot. No claim of convergence or established ASMR
efficacy. See the December research update for the rationale for
testing joint multirate autoregression before a multi-day flow run.
