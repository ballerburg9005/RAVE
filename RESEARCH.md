# ASMR research specification

**Canonical design and research requirements — consolidated 2026-11-29.** This document captures the project owner's firsthand listening experience, waveform observations and design decisions from the development discussion. Observations are not population-wide findings. Proposed mechanisms and diagnostic experiments are explicitly hypotheses. Earlier architecture decisions, literature references and exact historical metrics remain in [RESEARCH-HISTORY.md](RESEARCH-HISTORY.md); operational details are in [TRAINING.md](TRAINING.md).

## 1. Objective: a receptive state, not a collection of triggers

Learn from dozens or hundreds of long, unlabeled ASMR recordings and generate coherent, naturally varied stereo audio offline. A successful model should produce plausible sequences of physical actions and eventually sustained ASMR sessions, with the option of enhancing their effectiveness using listener feedback. It is acceptable to recombine learned actions in new ways; random fragments without relationships are not sufficient.

Three goals must be evaluated separately: **acoustic fidelity**, **action/scene coherence**, and **actual ASMR response**. A model can do well on one while failing the others.

### The initiation–maintenance hypothesis

The owner reports that an isolated sound is usually insufficient. A sequence of roughly 3–12 related actions (often around six) can establish a receptive mental state. These are approximate experiential counts, not mandatory labeled tokens or universal physiological stages. Spatial information, especially someone approaching an ear, appears helpful; ASMR can still occur without stereo spatial information, but reportedly less readily.

The 15–60-second interval originally proposed is the scale of a local initiating sequence or a window relevant to a tingle marker, not a ceiling on session duration.

| Phase | Owner's observation / hypothesis | Model implication |
| --- | --- | --- |
| Unprimed | Ordinary sounds may not produce a response yet | Do not classify all early quiet listening as failed generation |
| Optional priming | A prelude, potentially around a minute or longer, may make imperfect initiation more effective; a sufficiently accurate initiation might work without it | Learn low-intensity lead-ins and history rather than requiring a fixed duration |
| Initiation | Several related steps build receptivity; exact ordering and relationship may matter more than isolated trigger labels | Predict action transitions and retain earlier context |
| Partial initiation | A sequence may stall for 10–30 seconds while awaiting another compatible step; a slightly wrong sequence can feel like it is circling without resolution | Do not force constant event density, rapid completion or arbitrary cuts; test delayed completion |
| Maintenance | Once receptive, much sparser events may sustain the state for minutes | Model long gaps, changing activity and subtle reinforcing events |
| Tingles | Discrete strong responses can occur within the state; replay may sustain receptivity without repeating the same tingle | Separate transient reward from persistent state and novelty |
| Loss / re-initiation | State may lapse; timing and mechanism remain unknown | Allow recovery and new sequences without assuming a fixed refractory period |

Illustrative schematic, not measured state data:

```mermaid
flowchart LR
  A[Unprimed] --> B[Optional priming]
  A --> C[Initiation]
  B --> C
  C --> D[Partial initiation / stall]
  D --> C
  C --> E[Receptive state]
  E -->|Sparse reinforcing actions| E
  E --> F[State loss]
  F --> C
  E -. Intermittent response .-> G[Tingles]
```

Real ASMR creators may themselves spend minutes doing varied actions before a successful initiation occurs. This could be a stochastic search for a coherent combination rather than a predetermined six-action script. The objective is not maximum trigger frequency: aggressive, continuous stimulation may be worse than sparse compatible events.

### Actual generated-audio observation

During an approximately six-minute 12 kHz flat-prior sample, the owner reported increasingly appealing murmuring around minute four and a convincing approaching-the-ear/speaking-like sequence around minute five, followed by tingles and apparent maintenance. On looping, several earlier sections felt more appealing, but the same five-minute point did not cause the same tingle. Other seeds gave incomplete initiations. The owner explicitly warned that order, expectation, fatigue, familiarity and carryover may bias this observation. The exact checkpoint/seed for the reported tingle is not securely established in the conversation; this is an anecdote, not a replicated efficacy test.

This motivates multi-minute evaluation, state-aware feedback and testing optional priming. It does not prove the current prior has learned semantic planning, that 12 kHz is sufficient for final fidelity, or that a particular physiological state mechanism is correct.

## 2. What successful ASMR sounds like acoustically

### Preserve the actual signal, including what ordinary audio systems call noise

The owner observes that some microphone capsules are much more effective than others and suspects high-frequency sensitivity and fine time-domain detail. The exact causal feature is unknown: frequency response, transient response, self-noise, directional characteristics, proximity effects and recording technique may all contribute. This is not simply a request for brighter audio or artificial treble boosts.

Quiet friction, mouth sounds, breathing, whispered/unvoiced speech, sticky contact, crinkles, rustling, scratches and very small object movements are target signals, not nuisances. The owner reports that spectral noise reduction substantially damages ASMR. Generic speech-oriented optimization may favor intelligibility while suppressing nonlinguistic information essential to the target effect. Preserve this information even where it contributes little to average spectral power.

Do not indiscriminately denoise, isolate speech, dereverberate, normalize each clip independently, compress dynamics, limit peaks, smooth time structure or remove high bands. Test any such operation against unchanged, gain-matched native sources before accepting it. A cleaner or smoother reconstruction is not automatically better ASMR.

### Sparse, signed microtransients: high-priority fidelity requirement

The owner's Audacity observation across many recordings: most of the audio is quiet, but very narrow, nearly full-scale peaks appear as one-pixel vertical bars superimposed on otherwise ordinary waveforms. Some reach approximately 80% of full scale or higher without sounding loud in the sustained sense. In one inspected recording an event was estimated at 0.0003 seconds; 1, 2 and 5 ms events were described as more common. Some are biased strongly positive rather than symmetric. The prevalence and polarity depend on recording/action; the example inspected was not considered an especially extreme recording.

A screen pixel is not a measurement of physical width. Re-measure at native sample resolution. At 48 kHz:

| Duration | Samples |
| --- | ---: |
| 0.125 ms | 6 |
| 0.25 ms | 12 |
| 0.3 ms | 14–15 |
| 0.5 ms | 24 |
| 1 ms | 48 |
| 2 ms | 96 |
| 5 ms | 240 |

The working hypothesis is that these high-crest-factor, short events contribute to crisp tactile impressions without corresponding high average loudness. This is a priority to preserve, not a proven single cause of ASMR. Some events may be microphone contact or recording-chain artifacts; do not force all sources to exhibit them.

A model can match pooled absolute maxima and spectral magnitude while spreading a 14-sample peak into ringing, flipping polarity, changing its rise time or replacing an isolated event with continuous grain. A loss dominated by quiet-band leakage or averages can reward suppressing these events. Conversely indiscriminately rewarding peaks could produce false clicks.

Measure signed positive/negative extrema, local peak-to-RMS ratio, half-height width, slope, onset timing, energy concentration, polarity/asymmetry, sparse event count, missing/extra events and inter-ear co-occurrence/timing. Use source-relative thresholds, aligned waveform comparisons, active-band and per-ear measurements over sub-millisecond to 40 ms scales. Retain unmodified native waveforms. Do not maximize crest factor or impose positive skew globally.

**Implementation:** fidelity-v2 preserves peak/RMS/attack energy at millisecond scales; fidelity-v3 retains the full slow branch (128 coordinates at 46.875 Hz) and adds 16 coordinates per 64 samples (750 Hz), a signed sample-domain residual decoder and explicit sub-millisecond waveform/extrema/slope supervision. Packed cache width is 384. The fast latent interval is not itself an impulse width: within-block morphology must still be learned by the decoder. A packed latent is not proof that a generic prior will sample sparse events accurately. A conditional high-rate event/detail prior is a follow-up possibility, not implemented evidence.

### Spatial realism, not just panning

The owner reports some generated passages give the impression of a person remaining on one side for 10–30 seconds, moving toward the front or other ear, sometimes sounding like more than ordinary panning. Earlier 2D FDTD playback experiments were promising but the apparent movement was too much in a frontal plane. Full physical simulation is out of scope for the current audio-only project. Preserve authentic binaural cues without inventing a precise 3D position estimator.

Learn joint stereo, interaural level/time/phase relationships, coherence, near/far perspective and spatial continuity during an action. Do not enforce L/R symmetry: a performer may favor one side because of handedness, tools or mic layout. This is a possible explanation, not inferred handedness. Early small-codec reconstructions sounded like exaggerated stereo phasing without improved texture; the hierarchy sometimes sounded more hectic, shifting sides too rapidly. Test both source-matched spatial fidelity and plausibility of sustained position/transition rates, not stereo width alone.

## 3. What the prior must learn

The challenge is not merely generating audio at every sample or filling a 60-second attention window. Earlier RAVE+diffusion gave syllables or fragments, with effective organization estimated at milliseconds to perhaps 1–2 seconds. The newer flat DiT and hierarchy sometimes sustain action categories and positions for much longer, but their most salient failure remains diffuse, fragmentary behavior.

| Timescale | Target |
| --- | --- |
| Sub-ms to 5 ms | Signed transients and fine waveform morphology |
| 5–100 ms | Texture, attack, breathing, consonants, acoustic detail |
| 0.1–3 s | Deliberate gestures, tool motions, phrases |
| 3–15 s | Related actions, continuity, pauses, tool changes |
| 15–100 s | Multi-step initiation, partial completion, coherent scene development |
| Minutes | Optional priming, sparse maintenance, re-initiation, session progression |

Times are overlapping experimental scales, not rigid physiological boundaries. A higher-rate codec does not replace session planning. Similarly, a session planner cannot recover acoustic information discarded by the codec.

### Listening observations from the 12 kHz experiments

- Flat DiT: six-minute samples conveyed a nearby person more convincingly than isolated one-minute previews. Some passages maintained a location for many seconds, alternated murmuring with touching, or suggested tool handling, brushing, sticky contact and fabric. Much speech remained unintelligible; activities were often ambiguous.
- Seeds substantially changed perceived organization. More sampling steps were not reliably better: 32-step outputs could be smoother, 128-step outputs more concrete but harsher; neither guarantees greater ASMR. A listener's changing state and evolving training checkpoint confound casual comparisons.
- PCA hierarchy: speech-like sounds could become clearer and more person-like, yet also edgier, more hectic or granular. The owner continued to hear essentially the same large-scale fragmentation at 3–100 seconds despite improvements on 50 ms–1 s detail.
- All priors tended to overproduce **accidental handling**: mic bump/rubbing, fiddling, shuffling, indistinct movement rather than intentional touching. The owner says the professional source artist does not generally bump the microphone in this manner. This distinction is central: a believable scene must learn what a person is doing, not merely the average acoustics of movement.
- Some results were like ocean waves, a pillow/cushion or soft carpet rubbing, with intermittent speech-like snippets. A low submarine/tube/air-conditioner-like background and a rattling sound (likened to a distant dryer or low-RPM motorcycle) were reported in some generated/oracle outputs. These are subjective sound analogies, not identified physical sources.
- The reduced-rate reconstructed audio could sound smooth and non-offensive without its reference, yet much less faithful than simply downsampling the original to 12 kHz. Roughly doubling refinement did not appear to cure that character. Do not mistake pleasant lossy compression for faithful reconstruction.

Some source clips contained unusually aggressive loud brushing or sticky tapping; the owner had not fully quality-controlled the corpus and did not consider those excerpts necessarily representative. Distinguish overproduction by the prior from the actual corpus distribution before changing event sampling.

### Architecture direction and falsifiable tests

Maintain separate waveform and generative research tracks. Use proven RAVE-derived subband/convolution principles, not a wholesale import of real-time infrastructure. Train a long-context generative prior separately on frozen chronological latents. The existing flat DiT is a control; PCA coarse-to-fine flow and causal autoregressive continuous planner are experiments toward action ordering and persistent context.

Learn nonlinear predictive event representations, with within-recording negatives and multiple future horizons to distinguish gestures from background/recording identity. A learned event token need not be discrete or a speech token. Next-event stochastic prediction can be combined with diffusion/flow detail generation. Test beyond 60 seconds using genuinely contiguous same-source chunks; do not confuse overlapping independent local windows with learned session memory.

**Do not claim that global attention, low validation loss or positive scaffold dependence proves action semantics.** Evaluate with identical recent context, same target/noise/mask and shuffled older same-source blocks; score 0–2, 2–5 and 5–15 s separately and vary protected recent context up to tens of seconds/minutes as supported. Use pure-noise targets to avoid answer leakage. Compare aligned source, codec-only, guide-only, true guide + generated detail, disrupted guide + matched noise, and free generation. If real scaffolds still render gibberish or accidental rubbing, a larger planner alone may not help: fix representation or detail rendering.

For new diagnostics, quantify action persistence, transition statistics, idle-to-deliberate contact patterns, speech-like run lengths, repetition, spatial jumps, texture stationarity and event distributions against held-out source material. A pretrained analyzer may be useful as an auxiliary probe only if it can distinguish quiet ASMR events; no generic embedding or proxy replaces matched source and listening tests.

## 4. Randomness and a distinct background-layer product

The owner observed that diffuse/random generation sometimes appears to help ASMR simply by supplying more varied combinations. Several seemingly contradictory descriptions of real ASMR may coexist. Do not remove all randomness to force literal realism. First establish convincing primary sessions, then separately explore unusual but useful combinations and controllable texture layers for ASMR artists to mix into their own recordings.

One proposed experiment: learn distinct noise/texture patterns from ASMR rather than treat all stochastic content as interchangeable white/static noise. A soft pillow-like layer may be useful if it lacks unwanted tube-like noise and preserves native bandwidth. Explore unsupervised trigger clusters or learned conditioning, patterned starting latents or conditional residual noise. If modifying the diffusion noise distribution, train with or validate the matching distribution; arbitrary inference-time colored noise is not automatically a learned trigger control. Distinguish diffusion sampling noise from codec excitation and desired audible texture. Avoid turning an optional texture mode into the primary generator.

Compare reference alone, generated layer alone, and fixed-gain mixtures. Evaluate trigger character, intrusive artifacts, novelty, persistence and listener response rather than maximum intensity or layer volume.

## 5. Feedback: reward the sequence, not just the instant

The original idea is a button during listening that marks an ASMR response, then learns from latent sequences leading to that response and enhances future generation. Keep it unobtrusive. Distinguish tingle onset/intensity from receptive-state onset/end and session exposure; missing presses are not negatives. Preserve timestamps, actual playback position and seeks, checkpoint/seed, generation metadata and corresponding latent trajectory. Consider reaction-lag uncertainty and earlier priming/partial initiation, not just the last milliseconds.

A proposed state-aware reward model could score candidate sequences, estimate onset and maintenance/loss separately and later provide conditional generation/guidance. Start with candidate reranking before strong guidance; avoid amplifying latent values indiscriminately or producing continuous high-intensity triggers. Existing feedback capture is not a trained reward model.

Use intact versus reordered sequences, optional priming versus none, sparse versus dense maintenance, and randomized/ counterbalanced listening order. Record repeated plays, listener fatigue and carryover. Compare multi-minute sessions across seeds and source controls. These are proposed tests, not an established human-study protocol.

## 6. Data and recording constraints

The early corpus was approximately 16.38 hours from 37 recordings (31 train, six held out), all Opus in the reported snapshot. Much of it is intentionally from the same acoustic domain; the owner described a performer using many combined microphones (3Dio variants/clones, RØDE shotgun and other mics) and minor filtering. Mic identity is often not visible and manual labeling would be unreliable (rough estimate: partial identification in 60% of recordings, only around 50% accuracy). **No manual mic labels required.** Learn variation from unlabeled audio; known metadata may be used as a diagnostic rather than fabricated conditioning truth.

A roughly 100-hour HQ corpus is a practical target, not a proven minimum. Prefer distinct good-quality personal-attention and other ASMR sessions, quiet whispers, subtle material/contact noises, different deliberate actions and coherent transitions. Do not mix unrelated music or arbitrary audio to enlarge the dataset. The restricted domain may reduce sample complexity, but generalization and rare event coverage still require testing.

Preserve original stream/codec metadata; decode to stereo float PCM, keep gain and source identity. Use original YouTube audio instead of MP3 re-encoding; where available use lossless sources with permission. Upsampling cannot restore lost frequencies. Opus/AAC artifacts are a separate problem from model fidelity: synthetic degradation with known cleaner targets can test restoration, but do not silently denoise the corpus or hallucinate missing details as ground truth. Hold out complete recordings, deduplicate, preserve chronological offsets and avoid leakage across codec/prior splits.

## 7. Engineering decisions and quality gates

The 4–6 hour 12 kHz goal was to develop the entire pipeline and test sequences cheaply, not a hard training deadline. 12 kHz has only 6 kHz of usable Nyquist bandwidth; it can support many structural/statistical tests but cannot establish native high-frequency fidelity. Reuse compatible code at 24/48 kHz, not necessarily checkpoint weights or identical latent bitrate. A final multi-day native-rate run (potentially a week) is acceptable when justified.

No generic pretrained sound generator, mel/spectrogram-based generative representation or generic vocoder replacement. Auxiliary pretrained analysis or carefully validated perceptual losses are permitted. Use spectral losses where useful without discarding waveform detail. Do not simplify away RAVE capabilities to hit a budget. Do not sacrifice quality for backward compatibility. Do not assume the original RAVE is a quality ceiling: larger latent rate/dimensions, width, residual capacity, stochastic and critic architecture may be appropriate. Reduce batch or investigate memory/throughput optimizations first. Preserve reproducible baselines, version objectives and geometry.

### Evidence ladder

1. Engineering preflight on actual CUDA: native-rate data shape/finite checks, deterministic update and save/resume, stochastic/KL and adversarial execution, true configured architecture. This is not evidence of quality.
2. Fixed-example deterministic capacity test: does the model fit known native-rate examples without hiding missing details behind stochastic texture? Compare source-referenced spectra, RMS, peak amplitude, stereo/attack, signed-event timing/width and actual matched audio. Do not require a stochastic decoder to reproduce unknowable noise sample-for-sample; deterministic overfit is a specific diagnostic.
3. Source-selected microtransient challenge with matched v2/v3 clips and scoring center. Isolate loss versus geometry where supported; use equally seeded comparisons and report wall-clock and steps. Challenge selection is biased by design.
4. Held-out bounded production-trainer pilot on diverse excerpts; verify whispering, quiet crinkles, spatial cues and real event distributions. Preserve fixed and rotating panels. Only then consider expensive HQ production.
5. Longer codec representation training and staged stochastic/KL/adversarial refinement as justified by convergence and perceptual evidence. Earlier RAVE experience was noisy phase one followed by substantial adversarial improvements; do not equate unfinished phase one with total failure. Conversely do not expect adversarial refinement to restore information missing from the latents.
6. Freeze codec, regenerate latents, train and compare local/hierarchical/causal priors; evaluate multi-minute listening and long-history dependence. A fast packed transient stream may need its own conditional prior.
7. Evaluate response with real listeners and source references. A metric improvement, plausible voice or one tingle report is not proof of successful ASMR generation.

The original fidelity loss over-penalized leakage into near-silent frequency regions and could suppress almost everything. Fidelity-v2 adds a recording-scale floor, robust relative error and fullband/event amplitude supervision. The new v3 experiment preserves all existing fidelity terms while adding signed short-time detail and fast latents. Do not compare raw objective values across different loss profiles or silently resume incompatible weights.

**Historical snapshot, 2026-11-29 15:46:57 UTC:** the fixed-excerpt v2-long report at 17,180 updates showed mean spectral log error 0.768 dB (1.095 at 8,723), mean waveform SNR −0.704 dB (−1.964), absolute 1 ms peak gain error 0.399 dB (0.291), mean 1 ms attack error 2.902 dB (3.263). These were four training excerpts; peak agreement is not signed sub-ms morphology. This was a useful baseline, not an HQ pass or evidence that all transients survived. See [published report](https://github.com/ballerburg9005/RAVE/blob/ae40e2ba0af4755bae4e6b3c833eb093bf8b32de/report.json) for the pinned snapshot.

## 8. Evaluation and reproducibility rules

Use paired reference/reconstruction panels with at least three distinct examples and realistic context, fixed excerpts for trends plus rotating excerpts for coverage. A concatenated reference/reconstruction WAV helps compare without opening many files. Long generated samples (several minutes) are essential for sequence and receptive-state evaluation. Compare multiple seeds at frozen checkpoints, sampling steps, playback gain and method. Check original/codec-only/guide/free generation separately to localize problems.

The owner noticed 12 kHz samples sounded muffled in browser/TensorBoard versus clearer/brighter in mpv, while references were less affected. A 48 kHz playback-only export sounded normal. Standardize playback and save native-rate originals; resampling for browser comparison does not improve underlying fidelity. Float WAV peaks above 1.0 can clip on playback: use consistent attenuation rather than destructively normalizing training data.

Provide interpretable numeric reports for remote review, including band/temporal/spatial statistics and interventions, not only mean losses or subjective adjectives. Do not claim to have listened to unavailable audio. Distinguish what the report measured, what the owner heard and what is inferred. Publishing should show progress and avoid enormous uploads; retain explicit opt-in for public audio, bounded excerpts and numeric-only mode. Record dataset/checkpoint hashes, code revision, loss version, geometry, seed and exact commands for expensive runs.

## 9. Priorities

- First establish trustworthy native-rate microtransient fidelity against the current v2 control, before multi-day production.
- Independently use the frozen reduced-rate codec for action-structure research, especially the accidental-versus-deliberate motion problem and true older-history dependence.
- Investigate learned gesture representations and stochastic causal planning with local continuous detail; validate oracle rendering before escalating planner capacity.
- Later train the HQ prior on the accepted new codec; use a multi-rate conditional acoustic model if the fast branch is poorly modeled by the packed prior.
- Eventually integrate state-aware feedback and optional controllable texture layers.

These priorities are proposed engineering responses to the observations above, not claims that a particular architecture has already solved ASMR generation.


## 10. Optional learned recording-noise component (owner proposal)

The owner explicitly rejects conventional denoising of real audio. The proposal is to manually curate genuine background-only excerpts (AC, static, hiss) while excluding breathing, quiet friction and other wanted activity, then learn a separate additive noise representation. At full noise gain the decoder should reconstruct the original mixture faithfully; a slider should scale only the learned nuisance component. A high-quality isolated-noise set is useful supervision but does not make separation identifiable from mixed recordings alone. A future controlled synthetic-addition experiment can constrain branch leakage without modifying the actual source corpus. Preserve the complete existing codec capacity and treat this as optional, after fidelity gates. No removal pipeline or branch has been implemented. The new review-reel helper is solely a curation aid; see [TRAINING.md](TRAINING.md#optional-manually-curated-noise-floor-examples-review-only).
