# ASMR research specification

**Canonical design and research requirements — updated 2026-12-01.** This document captures the project owner's firsthand listening experience, waveform observations and design decisions from the development discussion. Observations are not population-wide findings. Proposed mechanisms and diagnostic experiments are explicitly hypotheses. Earlier architecture decisions, literature references and exact historical metrics remain in [RESEARCH-HISTORY.md](RESEARCH-HISTORY.md); operational details are in [TRAINING.md](TRAINING.md).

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

**Implementation:** fidelity-v2 preserves peak/RMS/attack energy at millisecond scales; fidelity-v3 retains the full slow branch (128 coordinates at 46.875 Hz) and adds 16 coordinates per 64 samples (750 Hz), a signed sample-domain residual decoder and explicit sub-millisecond waveform/extrema/slope supervision. Packed cache width is 384. The fast latent interval is not itself an impulse width: within-block morphology must still be learned by the decoder. A packed latent is not proof that a generic prior will sample sparse events accurately. A conditional global-local high-rate autoregressive prior is implemented and has passed a small diagnostic; production-scale free generation is not yet validated.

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

- Preserve the current native-rate deterministic codec as the reference. The owner reports excellent sharpness and near-reference quality on listened excerpts, with occasional localized defects; see the December update below.
- Establish a substantially trained native-rate flow baseline and compare long samples across seeds. Do not mistake reduction in quietness, increased activity or lower flow loss for better ASMR.
- Test the implemented joint global-local multirate autoregressive transformer on the same frozen full-corpus latents. Compare quality per GPU-hour and inference cost, not just parameter counts.
- Investigate explicit learned behavioral timescales and stochastic causal planning only as justified by evidence of inadequate organization. A planner cannot repair an inadequate detail generator.
- Eventually integrate state-aware feedback and optional controllable texture layers.

These are experimental priorities, not claims that the architecture has already solved ASMR generation.

## 10. Optional learned recording-noise component (owner proposal)

The owner explicitly rejects conventional denoising of real audio. The proposal is to manually curate genuine background-only excerpts (AC, static, hiss) while excluding breathing, quiet friction and other wanted activity, then learn a separate additive noise representation. At full noise gain the decoder should reconstruct the original mixture faithfully; a slider should scale only the learned nuisance component. A high-quality isolated-noise set is useful supervision but does not make separation identifiable from mixed recordings alone. A future controlled synthetic-addition experiment can constrain branch leakage without modifying the actual source corpus. Preserve the complete existing codec capacity and treat this as optional, after fidelity gates. No removal pipeline or branch has been implemented. The new review-reel helper is solely a curation aid; see [TRAINING.md](TRAINING.md#optional-manually-curated-noise-floor-examples-review-only).


## 11. Native-rate findings and next research questions (December 2026)

### Reconstruction has crossed an important perceptual threshold

The full-corpus dual-rate deterministic codec (30.06M parameters, native
48 kHz joint stereo) has now undergone approximately 204k cumulative
reconstruction updates and a second decoder-only adversarial refinement.
The owner describes the resulting reconstruction as nearly identical to
the reference in most respects, very crisp and sharp, with subtle
digital coloration resembling a slightly overdriven microphone and
occasional more obvious localized defects. The owner's illustrative
"98%" is a subjective listening analogy, not a measured percentage of
information retained or a controlled transparency score. These reports
do not establish performance across the entire corpus. The reviewer
has inspected numeric reports, not directly listened to these private WAVs.

A roughly 100 ms radio-like cutout/noise event has been noticed at a
consistent point in a preview through multiple training stages. Its
cause remains unidentified: encoder limitations, decoder optimization,
recording characteristics and other localized failure modes are possible.
Do not infer a particular physical source or a codec mechanism merely
from the analogy. The current reconstruction stage is sufficiently
convincing to investigate the prior without repeatedly changing codecs.

Adversarial training reduced spectral and periodic-texture errors,
but later iterations did not consistently improve SNR or waveform
fine-structure agreement. The encoder was frozen. Improvements in
plausible texture cannot guarantee recovery of lost information.
The owner stopped the second refinement after hearing diminishing
returns. More joint encoder-decoder training is a potential future
fidelity investment; prolonged GAN training is not a universal cure.

### Authentic static-like activity versus unwanted artifacts

Newer source recordings reportedly have much higher microphone
sensitivity and less spectral noise reduction; roughly a quarter
of the expanded dataset consists of older, more processed recordings.
These are owner estimates, not an independently labeled dataset analysis.
In the more sensitive recordings the owner finds it hard to locate even
five seconds of actual background-only sound: breathing, subtle
handling and movement occur very frequently.

A quiet-segment extraction experiment proved impractical as a reliable
background-noise supervision source because breathing and other target
sounds were usually present. Defer the optional learned noise slider
until genuinely isolated examples can be obtained. No noise-removal
pipeline should be introduced.

The owner specifically rejects artifact heuristics based on short
local acoustics: genuine capsule brushing, friction and turbulence can
sound virtually identical to static. Context may make the difference.
The proposed difficult-segment resampling strategy was shelved: it would
not explicitly classify an error as noise, but systematically emphasizing
high-error windows could change the effective distribution and overfocus
unusual contacts, overloads or recording defects. Keep the ordinary
random-window sampling distribution, preserve natural high-frequency
variation and use paired source-referenced diagnostics rather than
inventing correction targets. No artificial smoothing, density bonus,
noise-floor injection, or diversity amplification.

### Prior listening: restraint, eventfulness and fidelity

On the first rank-corrected 48 kHz hierarchy (45 minutes), two five-minute
seeds sounded recognizably like real acoustic activities but very
unsharp. The owner heard fewer activities and apparent triggers than
in the high-sensitivity originals. Some passages resembled casual
nearby fiddling, knitting or texture picking, rather than sustained
frontal personal attention. Speech seemed rare in one seed but appreciably
more frequent in another. Air-conditioner-like noise was not obvious;
the absence could reflect source variation or incomplete detail learning.
The sample diversity and speech-rate observations are provisional.
The owner preferred this restraint to the earlier 12 kHz model's hectic
overlapping activity; do not treat maximum event density as the goal.

With the improved refined codec and newly encoded latents, the second
hierarchy after 45 minutes sounded clearer and more active but jumpier
and still low quality. It continued to improve during the extended
five-hour experiment. This shows neither that the old calmness has been
lost permanently nor that the model has learned natural action density.
Different codec representations, stochastic seeds and checkpoint maturity
confound direct comparisons. Subtle breathing and texture becoming audible
can raise perceived eventfulness without any new higher-level action.
Compare multiple seeds and complete minutes at the same checkpoint and
playback level. Distinguish natural sustained attention from disconnected
motion, and calmness from underactivity.

### Generative learnability is now a primary engineering problem

A high-quality deterministic reconstruction representation is not
automatically a convenient prior distribution. The 48 kHz model retains
18,000 continuous scalar coordinates/s, versus 750 in the earlier
12 kHz baseline. This 24-fold coordinate count increase is not a measured
24-fold entropy or training-cost increase. The decoder has no obligation
to arrange latents into a simple distribution; the prior must learn their
dependencies. Conversely imposing strong KL regularization, arbitrary
quantization or smoothing risks sacrificing the very microacoustic
detail the project was designed to preserve. Maintain the existing
reference codec and test any new representation separately.

The working coarse-to-fine flow baseline uses a linear 64-dimensional PCA
scaffold per 1.365-second block, explaining 26.5% of the fitted normalized
training variance in the second 48 kHz experiment. Its conditional residual
flow must model the rest. The remainder is not synonymous with noise or
microtransients; it can contain behaviorally meaningful structure. The
current packed-frame transformer does not explicitly exploit the slow/fast
factorization already present in the codec.

An earlier detail model had a provable output rank bottleneck: patch 4
made the velocity output 1536-dimensional while the fixed linear head
was fed by width 256. Training could not span arbitrary residual
directions. Patch 1 and width 512 remove this particular restriction.
This correction is distinct from the still-open question of distribution
learnability. Do not interpret the earlier static-dominated sample as
evidence against flow matching in general.

### The transformer merger: joint global-local continuous prediction

The implemented diffusion-free architecture factors the distribution of
each packed block into slow and fast conditional likelihoods. Let H be the
previous complete block history, s the slow vector and f_i the i-th of
16 fast subframes:

```text
p(s, f_1, ..., f_16 | H) = p(s | H) × product_i p(f_i | H, s, f_<i)
```

The global causal transformer operates at 46.875 Hz on completed
slow+fast blocks; the local causal transformer conditions on its state,
the newly predicted slow vector and already emitted fast subframes.
Both are optimized together, with continuous joint-index diagonal
Gaussian mixture heads. This avoids discrete acoustic tokenization
and iterative flow inference. It does not eliminate the need to sample
750 local fast steps per second, and a finite diagonal mixture might
insufficiently represent tightly coupled latent coordinates. Teacher-forced
likelihood alone cannot prove stable free-running generation.
The original small diagnostic found history more informative than
the slow vector alone for fast prediction; it used a small corpus and
an imperfect codec, not the present production representation.

The hybrid causal event planner + conditional flow renderer is a
separate implemented experiment. The joint global-local transformer
does not currently contain an explicit learned 3–100 s or minutes-scale
planner. The multiscale architecture most relevant to the ASMR hypothesis
would learn such an additional level, but implicit long-context prediction
may already be sufficient. Do not force labeled triggers or a fixed six-step
program. Evaluate the simpler global-local factorization first on the
frozen full corpus, then increase context or explore a learned third
timescale if warranted.

### Transferable ideas and audiovisual comparison

Modern audiovisual generators illustrate why inferring physical causes
from audio alone may be harder than predicting acoustic consequences
when a scene representation is available. A future experiment could
learn predictive event abstractions with synchronized video during
training, then train an audio-only prior to generate those abstractions
without video at inference. This is a proposed multimodal teacher /
audio-only student direction, not an implemented feature, an assertion
that video is necessary, or permission to introduce generic pretrained
sound-generation weights. Short visually convincing audiovisual clips
do not establish multi-minute binaural fidelity or ASMR efficacy.

The transferable architectural idea is joint modeling at different
temporal and abstraction scales, not a claim to have invented
convolutions, flow matching, hierarchical transformers or mixture
density prediction. Plausible behavior learned without labels would be
interesting evidence of structure learning, but realistic sound alone
does not establish causal understanding or general intelligence.

### Decision rule for the next expensive run

Finish or preserve the five-hour flow baseline. It was still improving
at 180k updates; no demonstrated asymptote or quality guarantee.
Before committing days of GPU time, compare the implemented multirate
prior on exactly the same frozen codec and corpus, with a bounded
pilot and measured compute. Start with short-context acoustic
generation, then assess a longer context separately. Compare raw
likelihood only within the same representation/model objective; use
matched listening, reference-relative event/spatial/temporal
statistics, conditional diagnostics and wall-clock costs across
architectures. Do not alter the current codec or artificially adjust
event density just because one seed is too quiet or too jumpy.

See [TRAINING.md](TRAINING.md#native-48-khz-current-workflow-december-2026)
for commands, [RESEARCH-HISTORY.md](RESEARCH-HISTORY.md) for the dated
numerical record. The only established near-term target is a faithful
generative representation of real ASMR audio; actual listener response
still requires separate evaluation.

## 2026-12-19 — WORLD-ASMR separate implementation

The user reported the progressive/dual-rate codec was worse than RAVE in listening and pushed too much work into acoustic latent generation. That observation is subjective; no matched metrics were supplied. The new `world-asmr` branch deliberately does not modify those experiments. It uses stock RAVE v2.4 trained on the actual stereo corpus, full raw latents, 48 kHz unnormalized PCM, frozen BEATs context + measured stereo descriptors at 0.5 Hz, a 0.0625 Hz macro flow, bidirectional event flow, partial-noise variation of coarse source outlines, and a local conditional flow renderer with full-session macro context and fixed prior prefix. Listener feedback is opt-in, plan-only preference reranking; no unmarked negatives or codec weight updates. See [WORLD_ASMR.md](WORLD_ASMR.md) for the reasoning, one planned workflow, checkpoints and capped GPU budget.

Synthetic CPU integration tests pass (mock stereo codec, physical-only cache, all three flows, EMA resume, generation, reconstruction, oracle and overlap). This is not a reconstruction, ASMR quality, real BEATs, or RTX 3090 result. The actual held-out headphone gates remain mandatory. A 99% resemblance or improved tingles is an aspirational listening target, not an established metric or guarantee. No generic audio-generation weights are introduced.

Final hardening: default outline variation 0.55, macro-aligned crops and random interval inpainting, default rejection of durations beyond all training recordings, local latent transition objective, EMA, float32 cache and per-recording hashes. Paired reconstruction audit includes energy-weighted bandwise interaural phase error and latent consistency across chunk boundaries. Reward groups related outlines, accepts explicit training-reference marks but requires validation on generated groups, tracks continuous normal-speed playback, and penalizes out-of-distribution plans. Full-width synthetic CPU shape test exercised 1,800 events, 225 macro states and acoustic windows with 128-dimensional latents; local HTTP range and mark tests passed. The synthetic test still cannot establish real ASMR fidelity or GPU performance.


## 2026-12-20 — Owner-led WORLD-ASMR consolidated specification

The owner explicitly re-emphasized that their initiation–maintenance account above takes precedence as the personal design brief over external population averages. See [WORLD_ASMR_OVERVIEW.md](WORLD_ASMR_OVERVIEW.md) for an integrated implementation/status audit and additional research. Preserve optional priming, roughly 3–12 related ordered actions (often around six), partial-initiation stalls, minute-scale sparse maintenance, separate intermittent tingles, loss/re-initiation, deliberate physical actions, proximity and signed microtransient fidelity. The latest literature-driven 4 Hz acoustic tingle analysis is a supplemental reward head, **not** a replacement for the persistent receptive state or an instruction to maximize trigger density. The new branch's current player logs receptive selection at a mark but lacks onset/loss/exposure tracking; the old local `listener.py` already implements those event types and is a reuse candidate. Training a state model requires actual user reports; do not infer listener states from unlabeled artist recordings. The former dual-rate codec is retained only as a historical baseline; the user later preferred RAVE and objected to its acoustic latent workload. The stock RAVE branch still requires actual held-out fullband, binaural and native signed-transient reconstruction/listening gates. This research update does not change training code or establish quality. Full details, sources, specific prioritized no-retrain checks and budget are in the overview.
