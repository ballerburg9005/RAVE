# Technical training manual

For current priorities and a short command sequence, see [README.md](README.md). For the canonical ASMR research specification see [RESEARCH.md](RESEARCH.md). This manual retains the full earlier experiment history and technical instructions. Later sections supersede earlier experimental defaults; do not execute all sections sequentially. In particular the original small 12 kHz example and early time caps are historical, and the [current native 48 kHz workflow](#native-48-khz-current-workflow-december-2026) supersedes the early fidelity gates. All shell commands are one physical line.

## Install (Linux, RTX 3090)
```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# Install ffmpeg/ffprobe using your system package manager.
python asmr.py doctor --device cuda
```

## First 12 kHz experiment

```sh
python asmr.py ingest ~/ASMR pcm12 --rate 12000 --limit 12 --max-file-minutes 10
python asmr.py doctor --cache pcm12
python asmr.py train-codec pcm12 runs/codec12.pt --minutes 180 --steps 100000
python asmr.py reconstruct example.webm recon.wav --codec runs/codec12.pt --seconds 30
python asmr.py prepare pcm12 lat12 --codec runs/codec12.pt
python asmr.py train lat12 runs/prior12.pt --seconds 60 --minutes 90 --steps 100000 --codec runs/codec12.pt
python asmr.py generate runs/prior12.pt generated.wav --codec runs/codec12.pt --seconds 60
python asmr.py mark generated.wav 18.5 --score 1
```

Use real stereo files you have permission to process. Preview uses 12 kHz stereo (6 kHz Nyquist). Use separate PCM, latent and checkpoint paths for 24/48 kHz experiments. Ingest caches contiguous 120-second chunks, original channel relationship preserved; FFmpeg handles resampling. The codec saves held-out reference/reconstruction samples in runs/codec12-samples/ at first step and every 500 updates or five minutes. Inspect those before training the prior. --resume on either training command continues until the total --steps or new --minutes budget; do not change model/corpus geometry. Checkpoints are atomic. Codec validation split by recording is persisted and reused by the prior; no held-out recording may enter prior training. Latent cache and prior bind to the exact codec checkpoint file hash; do not overwrite that codec after preparing latents.

## Exact architecture
- PQMF: 16 bands per channel, original RAVE polyphase filter implementation; 32 input channels.
- Encoder: RAVE v2-small-inspired dilated residual units, stride ratios [4,2,2,2], widths 16/32/64/128/256; default latent 32, Gaussian mean/logvar. 512 waveform samples per latent = 23.4375 Hz. Default preview crop 15872 samples (1.323 s), 31 latent frames (rounded up to a whole hop). Decoder mirrors stages with transposed convolutions and amplitude modulation; stereo jointly encoded, no waveform skip connection.
- 24 kHz ratios [4,4,2,2], 48 kHz [4,4,4,2], maintaining the same latent time rate. Change --width 48 --depth 3 for a closer v2-small-scale network, after preview works.
- Reconstruction: waveform relative L1, multiresolution linear/log STFT with band weighting, stereo cross-spectrum and mid/side views. Mild KL warm-up. No GAN or noise branch yet; HQ parity is unproven.
- Prior: patches of four adjacent latent frames, 128-wide four-layer transformer, four heads, rectified flow velocity loss, full context attention. 60s = 1408 frames / 352 tokens; train with contiguous latent windows, global training-only per-dimension normalization, Euler sampling from noise. 32 denoising steps default. Exact sample duration can be trimmed.
- Generated float WAV, latent NPY and JSON metadata; feedback JSONL marks. No feedback model yet.
- Time budgets are targets, not measured GPU performance. CPU smoke tests use tiny synthetic stereo data; they cannot establish reconstruction or ASMR quality.

See [RESEARCH.md](RESEARCH.md). Original RAVE CC BY-NC 4.0 LICENSE retained. PQMF is extracted RAVE code; codec blocks are adapted offline versions of v2 architecture, not identical to original trained models.

## Compression artifact experiment (optional)

```sh
python asmr.py analyze pcm12 profile12.json
python asmr.py degrade pcm12 degraded12 --bitrates 24 32 48 64 96
python asmr.py train-codec pcm12 runs/codec12-robust.pt --degraded degraded12 --degrade-prob .35 --minutes 180
```

Profiles include source codec metadata, relative band energy, 95/99% spectral rolloff, stereo correlation, level difference, peak and clipping fraction. Rolloff is not a validated codec-cutoff detector. Inspect 48 kHz ingest for upper-band details. Optional augmentation caches aligned stereo Opus round trips, then uses degraded input and original PCM target for 35% of crops. It teaches robustness to additional compression, not proven removal of existing YouTube artifacts. Use the cleanest sources available. Compare against unchanged baseline; no blind denoising. AAC/MP3-specific restoration, clean targets and source-bandwidth-aware losses remain outstanding. Extra disk cache; no codec subprocesses in training loop.

## Training safety and diagnostics

Run doctor before starting a long job. It performs actual forward/backward/optimizer updates with the selected codec and prior geometry, reports CUDA/BF16, throughput, peak memory and (with --cache) verifies the corpus can support the requested context in both train and holdout. Synthetic speed excludes data I/O and checkpointing. Use matching flags if changing dimensions. CUDA is the default; CPU requires explicit --device cpu. Both trainers refuse accidental checkpoint overwrite and accept Ctrl-C once to stop and save after the current update. Metrics are appended to checkpoint-name.metrics.jsonl. Prior --codec enables generated audio previews in prior-name-samples; omit to avoid decoder overhead. Ingest --max-file-minutes caps duration per recording for initial tests; omit for full corpus. These are engineering checks, not audio quality or GPU speed guarantees.

## Live ETA

Both trainers print progress every 10 seconds (change with --progress-every 5). Estimates use smoothed measured updates per second, show remaining wall-clock budget, time to the absolute step cap, expected final step, and time to next scheduled checkpoint/preview. The finish ETA is the earlier of the time budget and estimated step cap; checkpoint writing may add time. Latent preparation also reports chunk-based progress. These estimates predict computation only, not when a model will sound good. Existing checkpoints remain compatible; restart with the same options and --resume to use the new reporting.

## TensorBoard (enabled by default)

```sh
pip install tensorboard
tensorboard --logdir runs/tensorboard --port 6006
```
Open http://localhost:6006. Scalars show total/reconstruction/KL or flow loss (every 20 optimizer steps), held-out validation, ETA and GPU memory. Audio shows original stereo reference and reconstructed or generated stereo clips at checkpoint intervals. TensorBoard playback uses clipped 16-bit WAV; original float WAV files are preserved for evaluation. Old metrics and preview WAVs are imported once when resuming a checkpoint without an existing event directory. Existing events past a resumed checkpoint are purged. --log-every changes scalar interval, --logdir overrides the run path, --no-tensorboard disables logging. Terminal ETA messages also show current training loss. Existing jobs must restart to use new code.

## Evaluate and generate long sequences

```sh
python asmr.py evaluate pcm12 runs/evaluation12 --codec runs/codec12-b64.pt --seconds 15 --clips 6
python asmr.py inspect-latents lat12 runs/latent-report.json
python asmr.py train lat12 runs/prior12.pt --seconds 60 --minutes 90 --steps 100000 --codec runs/codec12-b64.pt
python asmr.py generate runs/prior12.pt session.wav --codec runs/codec12-b64.pt --seconds 300 --overlap 20
```
Evaluation selects deterministic random held-out excerpts, reports waveform SNR, log spectral discrepancy, band energies, RMS/ILD and stereo correlation errors, and saves original/reconstruction pairs. Latent diagnostics estimate covariance effective rank, variance and frame-to-frame motion separately on train and holdout. Neither is a subjective ASMR score. New priors train on a mixture of unconditional and clean-prefix-conditioned flow matching. Generation of long sessions keeps the last 20 seconds of normalized latent context fixed at every flow step, appends only new frames, and decodes with overlapping context (not independent audio concatenation). Older prior checkpoints remain usable for short generation; continuation needs a new conditional prior. Codec checkpoints remain unchanged. No separate slow session planner or explicit receptive-state feedback model yet. `--unconditional` is an ablation for new runs. Longer generations are experimental and may drift or repeat.

## Listening feedback

```sh
python asmr.py listen session.wav
```
Open http://127.0.0.1:8765. Play the generated stereo WAV, press 1/2/3 for tingle intensity, R to mark receptive-state onset/loss independently. Playback, pauses, seeks, five-second exposure snapshots and explicit ratings append to session.sessions.jsonl. The server binds localhost only, serves the selected generated file and uses an opt-in local session token. No external telemetry. Keep the generated JSON/NPY alongside WAV. The browser may not play float WAV in all versions; use a compatible browser. No learned reward model yet; unmarked exposure is not inferred to be negative, and state markers are subjective.

## Prior stability and diagnostics

New priors track exponential-moving-average weights (default 0.999, warmup); validation and generation use EMA, with --raw-weights for an ablation. Older checkpoints load raw weights and can resume with a freshly initialized EMA. Uniform flow-time sampling is still the reference; --time-distribution logit-normal is an experimental 80% logit-normal / 20% uniform mixture. Resume requires the same distribution and EMA decay. Validation measures velocity errors at t=.1,.5,.9,.99 using identical held-out noise, compares against the analytic i.i.d. Gaussian predictor, and compares intact vs patch-reversed known prefixes. A positive prefix gain suggests sensitivity to ordering but is not proof of semantic understanding. Generated/reference latent statistics include temporal autocorrelation and changes at 0.1/1/5/15/30 seconds. Inspect TensorBoard flow_validation, generated_latents, and reference_latents. --solver heun provides a second-order sampler at twice the evaluations per step, for comparisons at equal model-evaluation budgets. Euler stays default. The default prior step cap is now 100000; --minutes still limits wall-clock training. No codec checkpoint changes.

## Prior evaluation and robust latent preparation

```sh
python asmr.py prepare pcm12 lat12 --codec runs/codec12-b64.pt
python asmr.py evaluate-prior lat12 runs/prior12.pt runs/prior-eval --codec runs/codec12-b64.pt --clips 4
```
Preparation now commits each latent chunk atomically and maintains partial.json. Ctrl-C preserves completed chunks; repeat with --resume. The final manifest only appears on completion; do not change the codec during extraction. Evaluation requires the exact latent cache and codec used for training and generates held-out references, unconditional samples, patch-shuffled reference ablations, and continuation samples with real held-out prefixes. JSON statistics cover full sequences and generated suffixes separately; the copied prefix cannot artificially improve the suffix scores. Shuffling is a temporal-order ablation, not a fair audio-quality baseline. Listen to generated and original clips; no automatic metric establishes ASMR efficacy.

## Diverse codec monitoring

The short reference.wav remains as a legacy comparable checkpoint sample. Each validation now also writes six deterministic, 10-second held-out clips by default under <checkpoint>-samples/diverse/clip-NN and TensorBoard diverse/clip-NN, covering distinct source recordings and varying RMS, dynamics and stereo differences (not semantic labels). Each clip has its own reference and reconstruction history. JSON and TensorBoard report averaged held-out waveform/stereo/spectral metrics. Change --audio-clips and --audio-seconds without changing training geometry or checkpoint compatibility. Training still samples random contiguous crops across training recordings, weighted by number of available windows; no validation clips enter training. For active jobs use evaluate on a stable copied checkpoint rather than changing the running process.

24 and 48 kHz are supported baseline rates, not verified HQ models. The codec has no trained adversarial refinement or validated restoration of pre-existing source compression. The higher-rate tests exercise shapes and gradients only; real audio fidelity is a separate gate.

## Multi-codec restoration experiment

```sh
python asmr.py degrade pcm12 degraded12-mixed --codecs opus mp3 aac --bitrates 32 48 64 96
python asmr.py train-codec pcm12 runs/codec12-robust.pt --degraded degraded12-mixed --degrade-prob .35 --minutes 180
``
MP3 uses a seekable file with Xing/LAME delay and padding metadata; AAC uses an M4A container, and only validated trailing frame padding is trimmed. Tests check exact sample count and alignment with broadband stereo noise at all supported rates. This adds real codec artifacts to training pairs, not a guarantee of recovering missing information from already-lossy YouTube recordings. Clean stereo originals (WAV/FLAC from an actual lossless recording workflow) are needed for a meaningful supervised restoration benchmark. Do not overwrite the baseline or reuse a prior trained on different codec weights.

## Experimental adversarial decoder refinement

Only after ordinary reconstruction is recognizable, compare an independent checkpoint:

```sh
python asmr.py refine-codec pcm12 runs/codec12-refined.pt --codec runs/codec12-b64.pt --minutes 30 --batch 8
python asmr.py evaluate pcm12 runs/eval-refined --codec runs/codec12-refined.pt --seconds 15 --clips 6
``

This follows RAVE's two-phase training principle: freeze the encoder, train multi-scale joint-stereo waveform critics with hinge loss and update the decoder using the original reconstruction loss plus adversarial and feature matching objectives. Default 500 discriminator-only warmup steps; FP32 for the experimental phase. The source checkpoint is read-only and the new checkpoint can be resumed using the identical command plus --resume. Encoder equality and actual decoder parameter changes are tested. This is an experimental implementation, not a proven HQ codec; it may worsen fidelity or generate artificial texture. Compare equal-rate original and refined models on held-out clips. For 48 kHz, first ingest at 48000 and train a matching base codec; do not upsample a 12 kHz checkpoint. Latent caches remain bound to exact codec hashes; select a final checkpoint before preparing them. No claim of restoration of pre-existing lossy artifacts.

## Share training metrics with Git

The repository is public; the reporting hook is opt-in. It sends numeric training loss, validation, ETA, spatial/latent diagnostics and TensorBoard scalar samples (plus checkpoint run names) to the separate `training-report` branch. No source audio, generated audio, source filenames, model weights, latent caches, TensorBoard text or raw event files are uploaded. Run names and numeric metrics are public if origin is public. The hook does not stage, commit or alter your working tree and works even when master has no new code commits.

```sh
git pull && python training_report.py --install
git push
```

Read the latest snapshot at `training-report:report.json`. To publish without a hook, use `python training_report.py --publish`; to inspect locally first, use `python training_report.py --export report.json`. The hook refuses to overwrite an existing pre-push hook or custom hooksPath. Disable it by removing the installed pre-push hook. If TensorBoard is unavailable to python3, sparse checkpoint metrics still work. Reports retain up to 24 recent runs and 300 samples per scalar. No automatic audio upload; use a private transfer for audio comparisons.


## Experimental spatial reconstruction fork

If ordinary training gives exaggerated or wandering stereo, first evaluate the stable base checkpoint on six held-out excerpts. Then optionally fork weights into a new run with a fresh optimizer:

```sh
python asmr.py train-codec pcm12 runs/codec12-spatial.pt --init-from runs/codec12-b64.pt --batch 64 --spatial-weight .25 --lr .0001 --minutes 15 --every 1000
```

The additional loss matches 10/40 ms energy envelopes, local interaural level differences, and normalized complex stereo covariance with a reference-dependent floor. It does not claim to recover missing phase detail, nor is it a denoiser. Default spatial weight is zero; old checkpoints resume unchanged. The new fork has its own step counter; the original checkpoint is never overwritten. Spatial validation metrics are recorded even with the baseline objective. Compare the same held-out references, not just a declining optimization loss. Local ILD/RMS/correlation metrics are added to evaluate and TensorBoard. If sound remains unrecognizable, investigate codec capacity, posterior noise and sample rate before training the prior.

## Acoustic forensics and rotating previews

Codec and refinement monitoring now uses three fixed held-out anchors plus three new excerpts per checkpoint, 20 seconds each by default. Set --audio-clips, --rotating-clips and --audio-seconds independently; existing weights and training objectives are unchanged. Short recordings fall back to training crop length. Fixed anchors support comparable curves, rotating examples expose failures hidden by a single sample. Reports include bandwise energy/flatness/coherence, short-time stereo trajectories, signed lag, envelope and fine-structure correlation, above-full-scale fractions and codec-hop-locked modulation. The latter is an artifact hypothesis test, not proof of causality. Float WAVs retain original levels; playback systems may clip peaks above 1.0. Reports appear at <run>-samples/preview-latest.json. No new dataset extraction is necessary.

## Public bounded audio diagnostics (opt-in)

```sh
git pull && python training_report.py --install --public-audio && git push
```

This explicitly enables sharing up to three stereo reference/reconstruction pairs (maximum 20 seconds each, 12 MiB total WAV bytes) from the latest run, plus detailed numerical acoustic analysis. Only share recordings you have permission to redistribute. Audio goes to the separate public training-audio branch, which replaces its snapshot rather than accumulating Git history; previous objects may remain accessible. Numeric metrics and sanitized evaluation reports remain on training-report. The older diverse/ preview layout is supported during an already-running job. No full corpus, weights, latents, or raw TensorBoard logs are uploaded. Disable audio with `git config asmr.publicAudio false`. The Git hook itself is unchanged and can be reinstalled safely. A Git push is required for each snapshot; no automatic network transmission from training.

The numeric report also aggregates ingest-time source profiles by cache: source count, duration, source codec counts (per chunk), RMS, clipping, stereo balance/correlation, bandwidth rolloff and band-energy quantiles. It does not rescan or upload the original corpus. At 24/48 kHz, published WAV durations are reduced equally across the three pairs to keep the 12 MiB cap; diagnostics still cover the full available preview up to 20 seconds at native rate. Local 20-second WAVs remain unchanged.

## Compact preview panel (current default)

At each codec/refinement checkpoint: one fixed 3-second anchor and two freshly selected held-out excerpts (6 and 12 seconds). They use different recordings where possible. The top-level reference.wav and new step-N.wav correspond to the 3-second anchor; an existing one-second reference is saved as legacy-reference.wav for old comparisons. The previous 20-second panel is superseded. Explicit --audio-clips, --rotating-clips, --audio-seconds override the default. Short test recordings may yield shorter previews. Public audio snapshots cap each pair to 3/6/12 seconds respectively, including old-layout previews, and use up to 16 MiB of native-rate float stereo WAVs (about 3.85 MiB at 12 kHz). No training data or full recordings are uploaded. Existing running trainers must resume to change preview selection; reporting can export the old layout immediately.

## Combined audio comparison (current)

Each checkpoint joins the 3s, 6s and 12s previews into one stereo reference and one reconstruction (21.5 seconds including two 250 ms silent separators). TensorBoard Audio uses just audio/reference and audio/reconstruction for new checkpoints. Match the same step in both. The latest reference.wav is a convenience copy; step-N.reference.wav is the immutable matching reference for step-N.wav, because longer clips rotate. Individual files and acoustic diagnostics remain available. Both TensorBoard tracks use one shared peak-safe gain, preserving relative levels; original float WAV files are unchanged. Existing events remain in the old TensorBoard tags. Resume existing training normally to enable this monitoring.

## Interventional codec audit

```sh
python asmr.py audit-codec pcm12 runs/audit-spatial --codec runs/codec12-spatial.pt --clips 3 --oracle-steps 60
```
Run against a stable checkpoint (atomic checkpoint replacement means it is safe to load during training, but use the same snapshot for comparison). This does not update any weights. It compares encoder mean vs posterior sample, zero latent, direct PQMF roundtrip, channel swap, quarter-gain input and fractional-hop shift. The latent oracle optimizes individual codes with the decoder fixed; a large improvement suggests the encoder/regularization is limiting reconstruction; a small improvement is inconclusive (local optimization and decoder capacity are alternatives). Fixed-frequency noise bursts with known stereo delay/gain are OOD stress tests. Filterbank evidence separates coherent reconstruction and orthogonal output, measures modulation spectra and stride-locked residual hypotheses. No scalar is claimed to predict tingle efficacy. Automatic lightweight real-clip probes run at preview checkpoints; disable with --no-audit-previews. Explicit audit reports go in runs/<name>/report.json for Git reporting.

### Latent information readout

```sh
python asmr.py probe-codec pcm12 runs/probe-spatial --codec runs/codec12-spatial.pt
```
Uses frozen encoder latents and a ridge regression trained on three 6-second clips per training recording, evaluated on separate held-out recordings. Targets include per-frame band energies, stereo ILD, complex covariance and flatness. Controls are source-preserving shuffled training latents and true source L/R energy only. Scores compare with predicting the training target mean; negative R² is possible. High readout accuracy means information is linearly accessible in the latents; low accuracy does not prove it is absent (nonlinear or longer-context readouts may help). No weights are modified. Both automatic audit snapshots and explicit probe reports are included in git push telemetry.

Public audio reports now include a time-resolved 50 ms energy/ILD map with the eight largest separated discrepancies, plus counterfactual gain, common time shift and smoothed stationary EQ tests. Corrections are fitted on alternating half-second blocks and scored on disjoint blocks; this tests whether simple nuisance transformations explain the residual rather than fitting an arbitrary correction to the scored data. EQ error is complex-STFT MSE, not waveform MSE. These are analysis-only diagnostics; no audio or weights are changed. High-frequency losses and nonlinear errors may remain after corrections. LLM inspection can compare local events and competing hypotheses without relying on a single metric.

## Fixed comparison panel and recovery of previous references (current default)

The 3/6/12-second panel is now entirely fixed by default. Training still samples random crops. To keep the exact earlier rotating examples from step 6000 (including a recognizable spoken segment), resume with `--preview-from-step 6000`. The original PCM offsets are recovered from panels/step-6000.json and checked against the saved reference WAVs. A persistent preview-pinned.json makes later resumes use the same panel without repeating the flag. To select a different earlier panel, specify its step; to reset to the default, remove only preview-pinned.json. Explicit --rotating-clips still supports random previews in unpinned runs. Fixed-panel metrics have a separate TensorBoard prefix fixed_panel_validation, since they are not comparable with old rotating or 3-second-only curves. Older step-specific reference and reconstruction WAVs remain intact. No training objective or checkpoint geometry is changed.

## Learning-rate continuation and matched experiments

An explicit --lr now overrides the restored AdamW rate on codec resume, retaining moments and RNG. Omitting --lr preserves the checkpoint's rate (fresh runs default to 3e-4). Earlier versions silently restored the old rate. To compare rates without modifying your model:

```sh
python asmr.py compare-codec-lr pcm12 runs/lr-spatial --codec runs/codec12-spatial.pt --rates .0001 .00003 .00001 --steps 300
python training_report.py --publish
```

Each candidate starts from identical model/optimizer/RNG state and uses identical random crops, with separate held-out recordings and a fixed evaluation panel. Reports include per-clip results, gradient norms, clipping rate and learning curves; no model is overwritten. This is a short screening experiment, not a proof of long-term convergence. Currently supports clean-input base codec checkpoints only. Run without simultaneous GPU training for accurate throughput and memory.

## HQ stereo architecture (new weights)

The original miniature codec remains `--architecture legacy` for old checkpoints. The separate `--architecture hq` uses RAVE v2-small-scale width 48, 64 continuous latents, weight-normalized dilated residual layers, resize-convolution upsampling (or --upsample transpose), a learned correlated stereo subband filtered-noise branch, valid center cropping, and per-example/channel/band-balanced fullband and subband spectral objectives. Native 12/24/48 kHz, constant latent frame rate. No external pretrained models. All old checkpoints and reporting remain available. HQ defaults to 4-second total input crops and beta .005 with 10,000-update warmup; the usable center excludes conservative receptive-field margins. Stereo swap and joint gain augmentation preserve both channels' relative level and paired target alignment. Test hardware first:

```sh
python asmr.py doctor --architecture hq --batch 8 --steps 20
python asmr.py train-codec pcm12 runs/hq12.pt --architecture hq --batch 8 --minutes 30 --every 500
```

This is a fresh architecture, not a compatible continuation of the old codec. The noise branch is a stochastic waveform component, not a spectrogram vocoder; evaluation uses deterministic absolute-position excitation. HQ is an engineering design, not yet a demonstrated quality result. Choose 24/48 kHz by ingesting original files at native target rate and training new weights. See the RAVE paper https://arxiv.org/abs/2111.05011 and upsampling study https://arxiv.org/abs/2010.14356 .

### HQ adversarial phase

```sh
python asmr.py refine-codec pcm12 runs/hq12-refined.pt --codec runs/hq12.pt --batch 4 --minutes 30 --every 500
```
HQ selects eleven joint-stereo critics: 3 waveform scales, periods 2/3/5/7/11, and 3 complex-STFT scales. The encoder remains frozen. Relative feature matching (HQ default weight 5), hinge GAN, balanced reconstruction and a critic-only warmup (default 500 steps) train the decoder including its learned filtered noise. After warmup critics update every 2 generator steps by default. Valid center crop applies to critic inputs and reconstruction objective. Separate checkpoints preserve phase 1. This is a native waveform generator; spectral critics do not synthesize audio. Adversarial refinement is not guaranteed to improve real ASMR until measured. Legacy refinement remains unchanged by default.

HQ learning rate now uses a persisted optimizer-update schedule: 500-update linear warmup from 10% of base, then 30,000-update cosine decay to 10%. --lr-warmup-steps, --lr-decay-steps and --lr-floor-ratio override. On resume, omit these flags to continue the exact schedule; explicit changes restart the schedule from current step with new settings. Legacy checkpoints remain fixed-rate unless explicitly scheduled. TensorBoard reports gradient norm, effective beta, posterior standard deviation and latent temporal variation. HQ CLI integration exercises fresh training, resume, frozen-encoder refinement, latent extraction, prior training and generation. Full-width CPU test exercises actual default architecture rather than only reduced-width layers.

### Larger diffusion transformer prior

After choosing a verified HQ codec, prepare a new latent cache and train with `--prior-arch dit`. Default DiT size is width 256, 8 layers, patch 4 (legacy remains width 128, 4 layers). Uses adaptive-layer-normalization zero initialization, rotary position encoding, Q/K RMS normalization, PyTorch scaled-dot-product attention, SwiGLU MLP, clean prefix conditioning and the existing flow objective/EMA/sampler. No pretrained weights. Old prior checkpoints load the legacy model. HQ doctor automatically benchmarks DiT unless --prior-arch legacy. Architecture references: https://arxiv.org/abs/2212.09748 and https://arxiv.org/abs/2404.10301 . Long-term perceptual coherence and ASMR receptive-state modeling remain unverified and distinct from waveform fidelity. The larger prior is not required to start codec training.

HQ doctor now optionally benchmarks real PCM reads/copies with --cache pcm12 and phase-2 critic+generator updates with --phase2. It reports separate peak allocated GPU memory for codec, adversarial phase and prior; no weights saved. HQ audit additionally measures the decoder with its noise branch disabled and exports that branch's energy relative to the total output, for distinguishing learned acoustic texture from excessive artificial excitation. Noise difference includes the nonlinear output interaction; it is not an isolated source waveform.

HQ's new default --noise-coherence complex predicts a complex cross-spectrum coefficient per frequency bin, mapped into the unit disk. This can represent stereo noise phase relationships rather than just same/opposite polarity. It enforces real DC/Nyquist endpoints and unit-variance excitation before channel-specific filtering. The early real-only HQ checkpoint layout remains loadable (use --noise-coherence real when resuming such a run); new training defaults to complex. Full-width optimizer-step tests now cover all three rates. This does not establish the accuracy of learned phase cues on the real corpus.

## Current training budget policy

All three training phases are open-ended by default: stop with Ctrl+C, or supply optional --minutes and/or --steps (absolute checkpoint update limit). Neither limit influences the learning rate or latent regularization. Fresh HQ training warms up over 500 updates then holds a constant base rate of 1e-4. Cosine decay is opt-in via --lr-decay-steps; existing persisted schedules remain exactly as saved unless explicitly changed. A changed LR on resume starts a constant-rate continuation with no repeated warmup unless requested. 12 kHz is a low-cost structural experiment, not a target for the final fidelity or a fixed-duration guarantee. The new HQ loss profile physical uses the same STFT analysis durations in seconds at all supported rates, including the PQMF subband loss. Old HQ checkpoints retain their saved/legacy loss profile on resume. This is a loss change only; no new waveform model weights are required to read old checkpoints. Final 24/48 kHz runs use fresh weights and original-rate sources.

## Native-rate regression coverage and realistic reference context

HQ previews and held-out evaluations reconstruct each excerpt using its actual adjacent PCM from the same chunk, then trim back to the selected reference. This prevents artificial zero-padding at every excerpt boundary. The lightweight HQ audit selects a longer excerpt and skips clips without enough valid receptive-field context. The test suite now exercises ingest, HQ training/resume, refinement, latent preparation, DiT training, generation and evaluation at each of 12/24/48 kHz, and checks whole-window versus blockwise latent and waveform equivalence. All use synthetic recordings to detect implementation defects; these are not perceptual-quality tests. The full-width optimizer-step tests separately cover the default model at every native rate.

HQ interventional audits use 6-second windows by default and score only the valid center. Latent oracle uses the HQ reconstruction objective (including the checkpoint's optional extra spatial term), rather than the old miniature codec loss. Channel swap, gain and fractional-grid-shift probes disable the stochastic synthesis branch for those comparisons to avoid conflating independent noise with deterministic equivariance failures. Noise contribution itself remains measured with a separate ablation. Synthetic stress signals include native high-frequency bands at 24/48 kHz. Short automatic audits are skipped if they cannot provide valid context.

## Long-run checkpoint and validation policy

HQ codec validation now also uses a source-balanced fixed cohort (two training-length held-out excerpts per held-out recording, evaluated one by one). TensorBoard validation/cohort_* and cohort-latest.json provide independent per-clip evidence. The lowest cohort reconstruction-plus-extra-spatial objective is retained as <run>.best.pt with metadata; this is not an ASMR perceptual-quality claim. Latest <run>.pt remains the continuation checkpoint. Optional --keep-every 5000 retains additional immutable step checkpoints when a validation checkpoint coincides with the milestone; choose --every that divides it. Hard links avoid duplicate storage until the latest checkpoint is atomically replaced. The final completed update at a normal stop or explicit limit gets a validation snapshot when possible. Git exports the numeric cohort report, never weights. The PCM sampler keeps at most 64 memory maps per sampler and avoids duplicate clean-input stacking. Sampling probabilities and RNG ordering are unchanged.

## Deterministic HQ bootstrap and signal-path initialization

The first HQ report showed effectively input-independent latents and noise-dominated output. New HQ runs use --signal-path scaled: input PQMF gain 32, Kaiming initialization of weight-normalized encoder/decoder layers, residual branch scale .2, small initial deterministic output and log-variance bias -8. Legacy checkpoint architecture is preserved by --signal-path legacy. Start a new run with --structure-only to train the encoder and deterministic waveform decoder without posterior sampling, KL or filtered noise. Once recognizable reconstruction and informative latents are demonstrated, fork using --init-from into a new checkpoint without --structure-only to train the full stochastic model. This is an explicit experimental gate, not a wall-clock schedule. Preparation/refinement of a bootstrap-only checkpoint is rejected. New training default --every 5000 (still a five-minute maximum between full validations). --structure-only also available in doctor. Do not compare raw losses across objectives or assume perceptual quality based on finite gradients.

During deterministic bootstrap all preview and audit reconstructions use the disabled-noise decode path. Posterior sampling in the audit is explicitly a counterfactual, not the training forward pass. TensorBoard logs encoder and decoder gradient norms after global clipping, stage flag, effective beta (zero in bootstrap), validation/preview wall time and cumulative overhead, plus training-only crops per second. Compare batch sizes by actual crops/s, not simply GPU allocation or steps/s. The benchmark reports real PCM crops/s.

## Transition from deterministic bootstrap to the full HQ codec

When --init-from points at a structure-only checkpoint and the new run omits --structure-only, the trainer resets the KL warmup counter and by default ramps both posterior excitation and filtered decoder noise from zero to full strength over 10000 optimizer updates. Override with --stochastic-warmup-steps if scientifically justified; 0 disables the noise ramp. Neither schedule depends on training duration. The latest checkpoint records stochastic scale and warmup, and resume continues the exact ramp. Best-checkpoint selection starts only after the ramp reaches 1, so reduced-noise validation cannot accidentally select a partially transitioned model. Loading a transitional checkpoint uses its recorded decoder noise scale; preparing a prior or adversarial refinement requires a fully enabled stochastic codec. Keep bootstrap and full-codec checkpoints separate.

## Fidelity-first HQ (new training, not a checkpoint conversion)

Use `--architecture hq --fidelity` on a new codec run or doctor. The preset uses width 96, latent width 128, 46.875 Hz latent rate (1024-sample hop at 48 kHz), all 11 dilated residual blocks on each side at full residual strength, learned transposed convolution, and complex stereo filtered excitation at two temporal resolutions. Stable initialization uses small initial residual weights rather than a permanently scaled residual branch. Posterior standard deviation uses a differentiable softplus plus a small positive numerical floor instead of a hard log-variance clamp. Noise gains have no hard upper clipping before the final waveform tanh. Fresh fidelity runs ramp stochastic excitation over 10000 optimizer updates and KL over 20000; step limits do not determine schedules. No automatic transition to adversarial training.

Capacity can be increased independently with `--width 128`, `--dim 256` and `--latent-rate-multiplier 4` (93.75 Hz). The 1x rate remains an explicit ablation. The fidelity objective adds physically scaled shorter and longer STFTs, per-view/band relative squared spectral error with quiet-detail log distances, stronger PQMF spectral supervision, and 1/2/5/10 ms waveform/subband peak, energy and attack losses. These are symmetric fidelity targets, not a forced treble boost. `--loss-profile rave` is an upstream-style relative squared and logarithmic fullband/subband spectral reference, with valid cropping and a silence floor (not a byte-identical upstream training implementation). All choices need empirical validation; the older preview remains available for the current diffusion test and does not constrain the new codec.

Fidelity refinement automatically uses critic width 96, 3 waveform + 5 periodic + 5 complex spectral views, uncapped internal channels, stronger per-example relative feature matching (weight 20), adversarial weight 1, and discriminator updates every fourth step. These are starting points, not numerically identical loss weights to upstream RAVE. Use the batch size that fits actual GPU memory; do not shrink the architecture silently. `doctor --architecture hq --fidelity --phase2` benchmarks the selected geometry/critics. Refinement also supports --keep-every for immutable snapshots. Native-rate capacity and adversarial GPU memory must be measured; CPU smoke tests do not demonstrate feasibility or sound quality.

The new `capacity-test` command fits a few fixed same-source training excerpts using deterministic representation only. Supply --steps and a new output directory, the native-rate PCM cache, and selected width/dim/rate. It exports matched reference/reconstruction centers, JSON metrics and short-event fingerprint per band/time scale; clip selection and scored center stay fixed across geometry ablations with the same seed/clip count/crop. It deliberately produces no generative checkpoint and does not establish generalization. The regular audit also reports 1–20 ms peak retention and matched reference-onset errors, alongside existing coherence, frequency and latent oracle results. Compare training-set capacity before committing to multi-day native-rate training; then validate on held-out recordings, and judge perceptual quality against same-rate originals. Do not infer a successful ASMR codec from these diagnostics alone.


## Experimental two-level prior: ordered event scaffold and acoustic detail

The existing flat DiT is a useful spatial/texture baseline. Do not overwrite its checkpoint or latent cache. The new standalone script trains a separate pair of flows with a training-only PCA of ordered approximately 1.36-second latent blocks. The coarse flow generates normalized event coefficients over the full 60-second window; the detail flow generates the remaining orthogonal acoustic residual conditioned on the generated scaffold. There is no loss of latent dimensions in the combined representation. Both models train on randomly masked clean prefixes, continue on block-aligned overlap, and use Heun sampling and EMA. The PCA basis is fitted on training recordings only and persisted. This is a learned linear acoustic representation, not a discovered semantic vocabulary; if the coarse representation is inadequate, a predictive nonlinear event encoder is the next experiment. Validation includes correct vs reversed unknown scaffold with identical noise and held-out windows. A positive gain is evidence of conditioning, not of ASMR efficacy. Both prior stages currently share the same window, not a true multi-minute session planner.

```sh
python hierarchical_prior.py train lat12-frozen runs/hier12.pt --codec runs/codec12-frozen.pt --batch 8 --every 2000
python hierarchical_prior.py generate runs/hier12.pt hier12-seed20.wav --codec runs/codec12-frozen.pt --seconds 360 --steps 64 --seed 20
```

Use the same arguments plus --resume after stopping. New checkpoint format is independent from asmr.py train/generate. Training is open-ended unless a step or minute cap is supplied; the existing GPU must be benchmarked. This experiment is not a reason to shrink the fidelity-first native-rate codec. Compare generated files using mpv, same fixed checkpoint and seeds, and matched global playback gain (float files may exceed full scale). Listen to long sessions as well as short previews. Subjective notes suggest prolonged spatial continuity, occasional initiation sequences, optional priming, and possible use as additive background textures for human artists; these are observations/hypotheses, not controlled efficacy measurements.


## Full-width native-rate preflight (before multi-day training)

The full fidelity preset is much larger than the small models exercised in routine CI. A successful short synthetic run cannot certify real-data training on the RTX 3090. Run the following on the actual 48 kHz stereo PCM cache before investing days:

```sh
python preflight48.py pcm48 runs/preflight48 --batch 2
```

This scans every PCM chunk for shape/dtype/finiteness, runs the actual full-width training CLI, checks a deterministic update plus preview, resumes for a second update, then tests a disposable fork with fully enabled stochastic excitation and KL. It checks the exact geometry, weights, checkpoint stage and native stereo preview. It only writes new files under the specified output directory. Add `--phase2 --phase2-batch 1` to test the actual full 13-critic adversarial update and frozen encoder; this can be done separately before committing to phase 2. A passed preflight proves only those execution paths, not convergence or ASMR fidelity. Benchmark actual batch size with doctor and keep model width/dim/depth intact; reduce batch only if necessary. Then listen to the matched original/reconstruction pairs from capacity-test before starting the long run. Existing codec and prior files are untouched.

```sh
python asmr.py train-codec pcm48 runs/fidelity48.pt --architecture hq --fidelity --structure-only --batch 2 --every 5000 --validation-minutes 30
```

The new validation interval avoids mandatory full previews every five minutes; the absolute step interval, first and final update still trigger validation. The latest completed codec update is saved atomically before expensive validation/preview work. For exact resume keep geometry, batch, stage and loss settings identical. Inspect free space before and during a week-long run: 48 kHz stereo float PCM costs approximately 1.29 GiB per audio hour, and previews, TensorBoard audio, and retained checkpoints accumulate. Do not switch to the stochastic or adversarial stage blindly based on elapsed time. Assess held-out reconstructions, preserve original-rate source information and use separate checkpoints at stage changes.

## Trigger-conditioned texture layer (research direction)

Background layers for real artists are a distinct use case from generating a believable performer. Learned clustering or a predictive event encoder could condition the prior on breath, cloth, brushing, tapping and other acoustic families without manually labeled training data. Correlated/colored latent initialization is a separate experiment: use the same noise process at training and generation, rather than feeding an out-of-distribution noise prior into an existing Gaussian-trained flow. The waveform decoder already has learned, spatially correlated filtered excitation; it is not a substitute for an action-level conditional prior. Use matched-duration, matched-seed and matched-gain comparisons to disentangle stochasticity, numerical solver resolution and audio fidelity. Preserve the current baseline.


## Browser playback quality and fast telemetry publishing

New TensorBoard audio events are encoded at 48 kHz using explicit high-quality stereo polyphase FIR resampling with a Kaiser window, followed by deterministic TPDF dither to browser-compatible PCM16. Reference and reconstruction use a shared gain after resampling to avoid intersample clipping; no per-channel normalization, EQ, dynamic compression, or alteration of original float WAV files. This is a playback-path experiment, not improved codec bandwidth. Older TensorBoard events retain the old encoding. Re-export an exact existing recording into a fresh audio-only run without restarting training:

```sh
python monitor.py runs/hier12-samples/step-14000.wav --step 14000 --logdir runs/tensorboard/hier12-playback48
```

Compare against the original TensorBoard event and the same disk WAV via mpv. For paired codec previews add `--reference runs/<codec>-samples/step-N.reference.wav`. New training processes automatically use the new encoding; already-running processes must be restarted to pick it up. Playback logs are larger at 48 kHz. This cannot guarantee identical output from the browser and ALSA device.

```sh
python training_report.py --publish --metrics-only
```

The scalar reader now skips large non-scalar TFRecord payloads emitted by our own monitor, retains resume purge markers and reports per-run timings. It is specialized to this repository's individual small scalar events, not a general-purpose TensorBoard parser. Metrics-only skips opted-in public audio diagnostics for that invocation without changing the stored preference or deleting previously uploaded audio. Normal `--publish` keeps that preference, reports audio-analysis progress and reuses unchanged audio pair diagnostics from a local cache. Capacity-test snapshots and hierarchy losses are included in the numeric report. No weights or corpus files are published.


## Fidelity-v2 normalization (fresh fidelity runs)

The first native 48 kHz capacity test showed a dramatic reduction of the old objective while real transients and strong frequency regions remained suppressed. In particular the sources had very little energy above the Opus cutoff. The old independent per-band relative squared error could heavily penalize tiny leakage there. New fidelity runs default to `--loss-profile fidelity-v2`: a per-recording common scale sets a relative floor, large relative squared errors use a pseudo-Huber form, fullband global magnitude supervision complements the bandwise loss, and 1–40 ms peak/RMS amplitude supervision preserves strong and quiet attacks using a common stereo scale. All old frequency resolutions, PQMF supervision, log magnitude, coherence and transient terms remain. Old checkpoints keep their recorded loss profile; `--loss-profile fidelity` explicitly selects the historical objective for comparisons. Do not compare raw objectives across profiles.

Repeat the same fixed-seed capacity test before committing days:

```sh
python asmr.py capacity-test pcm48-test runs/capacity48-v2 --steps 1000 --every 250
```

Compare RMS, peak, band error, transient retention and actual same-rate WAVs against the old capacity run. A better loss formulation is not proof of convergence or audio fidelity. Do not start production training until this gate is convincing.

## Research direction: autoregressive structure + continuous acoustic flow

The PCA hierarchy proves that the detail model uses a coarse representation, not that PCA learns action identity or multi-minute intention. The next experiment, subsequently partly implemented below, was proposed to learn predictive representations across multiple time scales, train a causal next-event model (discrete learned tokens or a continuous conditional distribution with a small flow head), and condition the existing full-resolution acoustic flow on that generated plan. Train on contiguous recording windows, evaluate long-history ablations beyond immediate acoustic continuity, and distinguish action consistency from low-level latent autocorrelation. A session planner should explicitly retain history beyond 60 seconds; avoid quantizing the waveform codec or replacing stochastic generation with deterministic next-latent MSE. This was the original proposal; the continuous autoregressive planner and experimental gesture tokenizer are documented below. A complete learned-token generation hierarchy is still not implemented.


## Experimental autoregressive continuous event planner (implemented)

Keep the running hierarchy unchanged. After stopping it, copy the completed checkpoint to an immutable path. This separate experiment freezes its PCA representation and EMA acoustic detail model. A new causal transformer with RoPE, Q/K RMSNorm and SwiGLU learns next-event continuous flow matching with strictly shifted causal inputs. Nonlinear causal hidden states also predict mean and RMS event summaries over approximately 1, 3, 10, 30, 100 and 300 seconds (subject to context length). These are fixed acoustic summary targets, not semantic tokens or a fully learned event tokenizer. The data loader joins neighboring chunks from the same original recording only, tolerating the sub-hop boundary truncation of the existing cache. Recording-level holdouts remain intact. A six-minute context is the default; shorter recordings may be ineligible.

```sh
cp runs/hier12.pt runs/hier12-frozen.pt
python autoregressive_prior.py train lat12-frozen runs/ar12.pt --hierarchy runs/hier12-frozen.pt --codec runs/codec12-frozen.pt --batch 8 --every 2000
python autoregressive_prior.py generate runs/ar12.pt ar12-seed20.wav --hierarchy runs/hier12-frozen.pt --codec runs/codec12-frozen.pt --seconds 360 --steps 32 --detail-steps 64 --seed 20
```

The continuous flow head samples one new event at a time, rather than averaging possible next events. The planner preserves history up to its trained context and generates the full sequence before the detail flow renders overlapping windows. The generated plan is saved alongside waveform and latent files. `--temperature` changes the starting noise scale for the event head (1 is the trained distribution; other values are experiments). Checkpoint hashes bind the planner to the exact frozen hierarchy and codec. Resume uses identical training arguments plus `--resume`. Evaluation compares correct and reversed older history with identical recent 3/10/30/60/100-second prefixes and matched noise. This is a test of historical dependence, not proof of long-term semantic understanding. Regression tests check causal isolation, deterministic sampling, plan retention and contiguous data loading. A nonlinear predictive event tokenizer, robust history ablations over more target positions, and an independent learned session-level representation remain future experiments.


### Expanded planner and long native-rate capacity gate

Fresh autoregressive runs now default to width 512, 12 causal layers, and stochastic future-event forecasts as well as future mean/RMS summaries. At the existing rank 64 and six-minute context this is about 46.5M parameters. High-noise training draws emphasize the use of past context; the multi-horizon objective samples valid causal positions and predicts actual distant event vectors. `--no-forecast` is an ablation, not the default. Long-history evaluation now averages four held-out positions and permutes older blocks while leaving the recent suffix intact. Previews default to 120s (`--preview-seconds`), and generation pads the plan to complete acoustic windows before trimming the output. The frozen PCA basis and detail flow are unchanged; this does not implement a nonlinear event tokenizer yet.

Before a multi-day 48 kHz run, repeat the short native-rate preflight under fidelity-v2 in a fresh directory, then use the exact same fixed real excerpts for an extended overfit test:

```sh
python preflight48.py pcm48-test runs/preflight48-v2 --batch 2
python asmr.py capacity-test pcm48-test runs/capacity48-v2-long --minutes 180 --every 2000
```

The capacity test now accepts wall-time budgets and/or absolute step caps, logs measured throughput, writes matched previews and report snapshots at step milestones or every five minutes, and saves a diagnostic model/optimizer/RNG state atomically for resume. `--resume` requires identical model, crop, seed, batch and objective settings; `--minutes` is the budget for the current invocation. This state is not a production codec checkpoint. Stop early if matched transients, waveform SNR, active band energy and stereo structure stagnate despite a falling objective. Compare actual audio, never raw objectives between profiles. If it cannot fit a few familiar examples, do not spend a week on generalization. If it can, follow with a bounded held-out production-trainer pilot before committing days; no test can guarantee final perceptual quality.


## Oracle scaffold comparison and predictive gestures

```sh
python scaffold_oracle.py lat12-frozen runs/scaffold-oracle --pcm pcm12 --hierarchy runs/hier12-frozen.pt --codec runs/codec12-frozen.pt --seconds 60 --clips 3 --steps 64
```

Use a frozen copy of the trained hierarchy. For each held-out excerpt this writes aligned source, codec-only reconstruction, PCA-guide-only reconstruction, real-scaffold plus generated residual, reversed scaffold with matched residual noise, and unrestricted hierarchy generation. Only the aligned variants receive reconstruction scores. All variants get descriptive spectral power and spatial statistics, including overall channel balance, sustained channel occupancy and short-term ILD jumps. **Do not impose stereo symmetry.** A real artist's preferred side may reflect handedness, microphone placement, tool use or recording setup. Compare against actual source distributions rather than treating sustained left/right preference as inherently unnatural. Handedness itself is not established by audio.

The new experimental nonlinear gesture tokenizer uses ordered latent patches, nonlinear compression, reconstruction of within-block motion, and causal prediction/retrieval of fixed future event targets over several horizons. Within-recording negatives discourage identifying the recording alone as a solution. Its targets still derive from the frozen PCA basis; this is not a proven semantic/action representation. Train it independently:

```sh
python gesture_tokenizer.py lat12-frozen runs/gesture12.pt --hierarchy runs/hier12-frozen.pt --codec runs/codec12-frozen.pt --batch 8 --every 2000
```

This trains the representation, not yet a complete replacement generative hierarchy. Its matched reference/guide previews isolate the representation's fidelity. A new conditional residual renderer and causal prior on these learned tokens are required before generating from this tokenizer. Compare the oracle experiment first; do not assume a better planner will repair a poor codec or detail renderer. The uploaded example was dominated by low-frequency energy, but excess relative to real recordings must be established against matched source data, not guessed from one sample.


### ASMR-specific fidelity requirement: sparse microtransients

Listening and Audacity waveform observation suggest that some effective ASMR recordings contain sparse near-full-scale peaks amid very quiet background activity. Such high crest factor may be important for crisp tactile sensations without high perceived sustained loudness. Do not equate short high peaks with unwanted loudness, apply peak limiting or dynamic compression indiscriminately, or discard recordings merely for having large crest factors. Audacity pixel widths are display-dependent and do not establish transient duration; measure at native sample resolution.

The fidelity-v2 objective already includes 1/2/5/10 ms peak, energy and attack supervision, plus 1–40 ms absolute event amplitude. The remaining concern is that matching pooled maxima does not guarantee peak width, steepness, sparsity or correct sample-scale timing. After the current controlled capacity test, evaluate matched source/reconstruction crest factor, top-percentile peak-to-RMS ratios, peak widths, onset timing and energy concentration at sub-millisecond (e.g. 0.125, 0.25, 0.5 ms) and millisecond scales, independently per ear and in occupied frequency bands. Check for both missing sharp peaks and artificial impulse artifacts. Use source-relative thresholds and compare event distributions rather than maximize crest factor indiscriminately. If defects are confirmed, add explicitly versioned transient supervision and test against the existing objective; do not modify the ongoing fidelity-v2 experiment or silently change checkpoint semantics.


Further user observation: in original Audacity recordings, individual spikes can be about 0.3 ms (approximately 14–15 samples at 48 kHz), with 1, 2 and 5 ms events more common. Some peaks are strongly one-sided (e.g. positive), superimposed on otherwise ordinary quiet waveforms. This is a reported observation, not a corpus-wide measurement. Preserve signed positive/negative peak excursions separately, local peak-to-RMS ratio, event width at relative amplitude thresholds, polarity/asymmetry, sample-scale attack slope, inter-ear timing and co-occurrence. Absolute-peak pooling and magnitude-only spectra cannot uniquely distinguish a pulse from its polarity inversion or a symmetric ringing approximation. Compare genuine transient statistics to aligned source recordings, including possible microphone/contact artifacts; do not impose positive skew globally, force channel symmetry, or synthesize arbitrary impulses. Use matched native-rate excerpts and distinguish source-referenced peak retention from perceptual evidence. Keep current capacity test unchanged.


## Dual-rate native 48 kHz microtransient codec (opt-in fidelity-v3)

The full 128-dimensional 46.875 Hz RAVE-derived main path is retained. A separate signed sample-domain polyphase encoder produces 16 posterior coordinates per 64 samples (750 Hz); the fast coordinates are packed chronologically into the existing slow-frame cache API, yielding 384 coordinates per 1024-sample frame. A learned overlapping sample-domain residual renderer receives both slow and fast latents. There is no raw waveform skip or fixed artificial impulse generator; no global polarity/left-right preference is imposed. The residual is summed without a new output limiter. Native float WAVs and normal inference clipping safeguards for browser previews remain distinct. All existing fidelity-v2 terms remain; fidelity-v3 adds signed extrema and energy-to-peak width proxy at 0.125/0.25/0.5/1/2/5 ms, target-event-normalized signed waveform and slope supervision. The separate event weighting prevents a small number of strong sparse events from being diluted by the many quiet samples. No high-frequency bands are removed.

```sh
python preflight48.py pcm48-test runs/preflight48-micro --batch 2 --transient-dim 16 --transient-stride 64 --phase2
python asmr.py capacity-test pcm48-test runs/capacity48-micro --transient-dim 16 --transient-stride 64 --minutes 180 --every 2000
```

This retains exactly the previous default fixed excerpts for comparison. If those excerpts have insufficient observed pulses, use the source-selected challenge, which ranks actual candidate centers by detected sub-half-millisecond events and preserves recording diversity:

```sh
python asmr.py capacity-test pcm48-test runs/capacity48-micro-challenge --transient-dim 16 --transient-stride 64 --transient-challenge --score-seconds 3 --minutes 60 --every 2000
```

For a strictly matched challenge baseline, run the same challenge flags and seed without `--transient-dim` (fidelity-v2). Capacity reports now include independently per ear: sparse reference/reconstructed event counts, missing and extra events, signed polarity agreement, half-height width, amplitude and timing errors. Detection uses a local 20 ms RMS/absolute source-relative floor, 1 ms event separation, and a 0.25 ms matching tolerance. These are diagnostics, not claims about perceptual causality. Old snapshots are unchanged. Synthetic regressions cover 14-sample positive and negative pulses, phase inversion, smearing, fast-path gradients, packing order, checkpoint reload and decode overlap. The isolated new branch and loss were tested on CPU with a mock slow trunk; the exact complete CUDA pipeline is not independently verified.

Only after convincing real-data capacity and held-out tests:

```sh
python asmr.py train-codec pcm48 runs/fidelity48-micro.pt --architecture hq --fidelity --transient-dim 16 --transient-stride 64 --structure-only --batch 2 --every 5000 --validation-minutes 30
```

Resume and stochastic-stage forks inherit saved transient geometry unless explicitly overridden. Existing models and training runs remain unchanged. New codec weights cannot resume old nontransient checkpoints. Packed latents can use the existing cache format and continuous prior interfaces; an explicit multi-rate generative prior is still desirable for accurately sampling sparse events, and no existing 12 kHz prior is compatible with the new codec. No guarantee of final perceptual fidelity until testing. 


## Optional manually curated noise-floor examples (review only)

The owner proposes a separately supervised learned additive noise component, with an adjustable decoder gain, not a denoising pipeline. Preserve breathing and quiet ASMR as signal. Before modifying the codec, collect background-only examples from multiple recording environments.

```sh
python noise_floor.py pcm48 noise-review.wav
```

This CPU-only helper scans all original recording identities in the native cache and selects one relatively quiet, stationary six-second excerpt per recording by default. It writes one stereo 48 kHz float WAV with four seconds of exact digital silence between excerpts. Optional Audacity labels (`noise-review.labels.txt`) and a JSON manifest record source and timestamps. Alternatively pass the original media directory instead of the cache; that decodes stereo media directly. No filtering, gain normalization, spectral subtraction or noise reduction occurs. Digital silence and near-silent padding are excluded from selection. Candidate ranking is heuristic; quiet breathing, movement and real ASMR can still be present. Manually reject those excerpts. Do not ingest the review reel or separators as noise training data. Export only approved excerpts at their original levels, outside the ASMR corpus. The codec and running tests are unaffected.

```sh
python noise_floor.py pcm48 noise-review-extra.wav --seconds 8 --gap 5 --per-file 2
```


## Non-diffusion dual-rate autoregressive transformer (experimental)

`multirate_transformer.py` operates directly on the fidelity-v3 codec's
phase-major packed latent. At 48 kHz / hop 1024 / stride 64, the global
causal transformer sees 46.875 positions/s (one 128+16×16-coordinate
block per position). It predicts the next slow vector; a separate local
causal transformer predicts sixteen 16-coordinate fast vectors, conditioned
on the current slow vector and global past. Both prediction heads use
continuous joint-index diagonal Gaussian mixtures with likelihood training,
not discrete quantization, flow matching, diffusion, or deterministic MSE.
Generation uses global and local KV caches. Local fast sampling is still
sequential; grouping reduces global attention length, not the number of
fast sampling steps.

**First test: frozen capacity checkpoint.** After the three-hour run
finishes, without changing its weights:

```bash
python multirate_transformer.py train pcm48-test runs/micro-ar-probe --codec runs/capacity48-micro/capacity-state.pt --minutes 10
```

This deliberately excludes all four capacity-fit sources from predictor
training and validation, then splits remaining recordings by source. If
there are fewer than two independent recordings left, use a larger PCM
cache and `--allow-new-pcm` (source identifiers must remain consistent).
The training budget starts after encoding; the listening previews follow
training. The 128-block default context is only about 2.73 s, intended to
test local predictability cheaply, not long-horizon action planning.

Read `report.json`: held-out normalized fast latent MSE and conditional
negative log likelihood (nats per coordinate) are reported for full
conditioning, history without current slow, current slow without any
history, and neither. These are learned likelihood comparisons on the
same held-out windows, not exact differential entropy estimates. A
persistence MSE baseline is also reported. The model trains with
conditioning ablations, so missing inputs are not wholly novel at test
time. `codec-reference.wav`, `slow-only-zero-fast.wav` and
`real-slow-generated-fast.wav` compare the decoder's true latent
reconstruction, zero fast branch, and sampled fast branch given real slow
latents. These are diagnostic audio, not a claim of production generalization.

To sample both streams freely:

```bash
python multirate_transformer.py generate runs/micro-ar-probe/transformer.pt micro-ar.wav --codec runs/capacity48-micro/capacity-state.pt --seconds 6
```

For a production codec and matching prepared full-corpus latent cache,
use `--latent-cache` with the first positional argument being that cache.
The existing contiguous window loader retains recording-level holdouts;
normalization is fit only on training recordings. Scale context, width,
layers and batch explicitly after profiling GPU memory. For example, a
context of 2816 blocks covers about 60 s. This is a separate experimental
prior: legacy flow/DiT and codec training paths are unchanged. Resume with
identical model/data arguments and `--resume`; `--steps` is a total
step cap, `--minutes` a per-invocation training budget.

Run CPU architecture regressions with
`python -m unittest discover -s tests -p test_multirate_transformer.py`.


## Controlled adversarial capacity follow-up

If deterministic capacity reconstruction plateaus with metallic codec
artifacts, test the existing full HQ critics before redesigning the codec
or training the prior further:

```bash
python capacity_refine.py pcm48-test runs/capacity48-micro-adv --codec runs/capacity48-micro/capacity-state.pt --minutes 30
```

The original checkpoint is read-only. The diagnostic uses the exact original
PCM windows, freezes the encoder, and keeps decoder excitation off. It
trains the full-width HQ critics (100 critic-only warmup steps) and then
the decoder with the original reconstruction objective, adversarial loss
and feature matching. Step 0 is the original codec reconstruction; later
WAVs have the identical source, alignment and gain. Separate held-out
examples reveal whether the effect extends outside the four fit windows.
The diagnostic is intentionally not a production codec, and cannot
establish corpus generalization. Resume using the same settings plus
`--resume`. Listen for metallic ringing, broadband artificial texture,
and preservation of the original sub-millisecond events; a GAN may
improve texture while worsening waveform metrics or vice versa.


## Disposable end-to-end flow test on a deterministic corpus codec

After a short random-window codec run, stop it or copy a stable checkpoint.
Do not use the four-excerpt capacity checkpoint for this test. The explicitly
opted-in diagnostic cache is not a production latent cache; this bypasses
only the stochastic-stage eligibility check, not the cache/codec/split checks.

```bash
cp runs/micro-generalization.pt runs/micro-generalization-frozen.pt
python asmr.py prepare pcm48-test lat48-micro-probe --codec runs/micro-generalization-frozen.pt --diagnostic-codec
python asmr.py train lat48-micro-probe runs/micro-flow-probe.pt --codec runs/micro-generalization-frozen.pt --diagnostic-codec --prior-arch dit --seconds 12 --patch 1 --width 384 --layers 6 --batch 4 --minutes 45 --every 2000 --preview-steps 32
python asmr.py evaluate-prior lat48-micro-probe runs/micro-flow-probe.pt runs/micro-flow-listen --codec runs/micro-generalization-frozen.pt --clips 3 --steps 48 --solver heun
```

All 384 latent coordinates enter a single token at 46.875 Hz; no
quantization or discarded fast coordinates. This is a short-context
rectified-flow baseline only, not a replacement for the causal
multi-rate transformer. Keep the frozen checkpoint unchanged if resuming.
The training budget does not include cache preparation/evaluation.
Codec-reference, freely generated, shuffled and real-prefix continuation
previews distinguish codec fidelity from failures of prior sampling.


## Required telemetry for assisted experiments

Every experiment discussed with a remote reviewer should end with a numeric
report publication. Do not rerun an experiment just to publish its metrics.

```bash
python training_report.py --publish --metrics-only
```

To enable automatic numeric publication from future `asmr.py train-codec`,
`train`, `refine-codec` and `evaluate-prior` commands, once per checkout:

```bash
git config --local asmr.autoReport true
```

Training checks for publication at validation boundaries (at least 15 minutes
apart) and publishes on normal completion, including graceful stops.
Prior evaluation publishes on completion. These hooks are opt-in and
metrics-only, even when public audio is separately enabled. Publication
errors are reported without discarding local checkpoints. Processes
launched before the update need manual publication; never restart training
just to obtain telemetry. For other diagnostic scripts, append
`&& python training_report.py --publish --metrics-only` to the command.

The reviewer should inspect the `training-report` branch, especially
`run-micro-generalization.json`, `run-micro-flow-probe.json`,
`evaluation-micro-flow-listen.json` and other `run-*.json` /
`evaluation-*.json` summaries. These contain numeric results without
weights, source PCM, audio files or original recording names.
A missing or stale report is not evidence of failed training.
Disable automatic publishing with `git config --local asmr.autoReport false`.


## Slow-decoder grid modulation probe

The deterministic dual-rate codec can optionally use an additional
reference-relative stride loss, `--grid-weight`. It penalizes excess
phase-locked first-difference power variation on the slow and combined
waveforms, with no inference filter or model geometry change.
It is not a guarantee of artifact-free synthesis. Compare waveform
accuracy, spectrum, spatial cues and matched listening previews, not
just the grid statistic.

```bash
python asmr.py train-codec pcm48-test runs/micro-grid.pt --init-from runs/micro-generalization.pt --architecture hq --structure-only --seconds 6 --batch 2 --phase-weight 2 --grid-weight 4 --steps 1000 --every 1000 && python training_report.py --publish --metrics-only
```

This uses the same starting checkpoint and step count as the phase-only
and original-loss control forks. Grid weight 4 is exploratory, not tuned.
Original validation loss is unchanged. The grid weight is saved in the
checkpoint and restored on resume. The penalty can be zero even when
reconstruction is inaccurate, so retain all other fidelity objectives.


## Unattended full-corpus 48 kHz money run

```bash
git pull && python overnight48.py --hours 10
```

Uses the full `pcm48` cache (creates it from `~/ASMR` at 48 kHz
only if absent). Requires CUDA and at least eight independent eligible
recordings. Existing partial PCM caches are not overwritten. The driver
uses existing matched micro-phase and micro-grid probes or runs the
missing short grid probe if possible. It accepts the grid penalty only
when modulation improves without excessive loss of SNR, spectral or
spatial accuracy; otherwise it uses the phase-only objective.
It starts the full-width deterministic dual-rate codec **fresh**, with
the complete corpus split by recording, rather than inheriting the
small fitted capacity test. The latent geometry stays 128 slow plus
16 fast coordinates per 64 samples (384 packed coordinates per 1024
samples). No denoising, quantization changes, stochastic excitation or
automatic adversarial stage.

The driver saves `runs/money48.pt` (latest/resumable),
`runs/money48-selected.pt` (immutable at each selection, best among
completed segment endpoints according to the documented heuristic),
`runs/money48/report.json`, and matched previews under
`runs/money48-samples`. It resumes on a subsequent identical invocation
with a new time budget. It stops on low disk, two large validation
regressions or persistent severe stalled grid artifacts; these are
heuristics rather than guarantees of perceptual quality. The 10-hour
budget includes the optional grid probe but not missing-cache ingestion
or final report publication, and checkpoints/validation can overrun
the boundary slightly. Numeric-only telemetry is enabled and sent to
the training-report branch during training and at completion.

The continuous multirate transformer can learn deterministic encoded
latents; it does not intrinsically require a VAE's stochastic synthesis
branch. After listening and selecting a stable codec, copy it to a new
frozen checkpoint before using `prepare --diagnostic-codec` and
`multirate_transformer.py train --latent-cache`. The current preparation
flag explicitly acknowledges that stochastic training was not performed;
it is not a perceptual quality certification. Never resume codec training
on the exact file referenced by a prepared latent cache. Do not start
prior training automatically from a poorly reconstructing codec.


## Full-corpus deterministic adversarial refinement

```bash
git pull && python asmr.py refine-codec pcm48 runs/money48-gan.pt --codec runs/money48-selected.pt --deterministic --seconds 6 --batch 1 --minutes 60 --warmup 200 --lr 5e-5 --adv-weight 1 --fm-weight 10 --every 500 --keep-every 500
```

Uses randomly selected windows from the full corpus, not the capacity
test. The encoder and unused stochastic noise modules are frozen;
the original reconstruction, phase-sensitive and grid-modulation
objectives are retained. All thirteen fidelity critics remain enabled
(default width 96), with a 200-update discriminator-only warmup and
subsequent discriminator updates every four steps. The lower generator
and discriminator learning rate and feature matching weight are
conservative experimental choices, not a tuned optimum.

The step-0 matched preview is produced before any training. Compare
`runs/money48-gan-samples/step-0.wav`, later step WAVs and
`step-0.reference.wav`. The panel uses the same fixed selection
algorithm, source split, seed and duration as the money run. Numeric
telemetry is automatically published if enabled. Intermediate checkpoints
are retained every 500 updates, so a worse final result need not be used.
Resume with identical options and `--resume`; time budget is per
invocation. Never overwrite the source checkpoint while refining.
The saved checkpoint explicitly retains structure-only status, so
latent preparation still requires `--diagnostic-codec`. No stochastic
noise is added in training or reconstruction. The encoder is checked
against the original state at every checkpoint; latent values are
therefore unchanged for the same PCM and inference settings, although
the cache still binds to the complete checkpoint hash.

This is normal full-corpus phase-2 training, not a proof of perceptual
transparency. Compare natural texture, transients and stereo against
the original reconstruction, and stop or adjust if quality regresses.


## Native 48 kHz current workflow (December 2026)

**Current research workstation snapshot, 2026-12-01.** These are the actual
full-corpus experimental paths, not mandatory filenames for new users.
The native-rate gate is sufficiently convincing for prior research,
not a declaration of transparent reconstruction or successful ASMR synthesis.
The earlier 12 kHz, capacity and preflight commands are historical controls.

### Model geometry and fidelity contract

- 48,000 samples/s, joint stereo; 16 PQMF bands per ear; base width 96,
  depth 3, full residual signal path, transposed-convolution upsampling.
  Approximately 30.06M codec parameters.
- Slow posterior mean: 128 coordinates every 1024 samples (46.875 Hz);
  fast posterior mean: 16 coordinates every 64 samples (750 Hz).
  Chronological fast subframes are packed with each slow frame to width 384.
  Decoder adds a learned sample-domain residual to the reconstructed
  multiband base. No raw waveform skip.
- Fidelity-v3 and phase weight 2 preserve native multiresolution magnitude,
  signed waveform/slope, spatial relationships, short peak/RMS/attack
  morphology and subband structure. Deterministic structure-only operation:
  posterior noise, KL optimization and decoder noise excitation are disabled.
  The architecture supports a variational posterior; the trained model
  should be described as a deterministic autoencoder, not a regularized VAE.
- Grid weight 0 is the selected experimental continuation. No preprocessing
  denoising, peak limiting, speech isolation or artificial treble boosts.
  Static-like microphone contact and breathing may be desired signal.
  Do not change sampling to preferentially target presumed artifacts.

### Current checkpoints and run lineage

| Path | Meaning |
| --- | --- |
| `pcm48` | Native full corpus; 150 recordings, 128 train / 22 held out |
| `runs/money48-selected.pt` | Selected initial deterministic codec, step 101953 |
| `runs/money48-grid-off.pt` | Continued deterministic codec, grid penalty disabled, step 102192 after nine-hour continuation |
| `runs/money48-v2-gan.pt` | Second deterministic decoder-only adversarial refinement |
| `runs/codec48-v2-frozen.pt` | Immutable copy of the selected refined checkpoint |
| `lat48-v2` | Exact frozen codec cache, 1963 chunks / 63.48 audio hours |
| `runs/hier48-v2.pt` | Corrected hierarchical flow baseline |
| `runs/hier48-fixed.pt` / `lat48-frozen` | Earlier corrected flow baseline on the previous codec; retain separately |

The new cache has approximately 8.23 GB of raw float16 latent payload
(63.48 h × 18,000 coordinates/s × 2 bytes), excluding metadata and alignment.
Check `df -h .` before creating another cache or retaining large checkpoints.
A previous full-disk error interrupted an earlier hierarchy run. Atomic
checkpoint replacement requires room for both existing and temporary copies.
Do not indiscriminately remove unique checkpoints, frozen dependencies or
source files. Avoid `--keep-every` for long GAN runs unless disk is budgeted.

### Reproduce the latest codec continuation (historical; already completed)

The grid-off fork was initialized from the selected initial codec with a
fresh optimizer; its later nine-hour continuation resumed that optimizer.
Do not run this command against the current checkpoint merely to reproduce
a historical result; it would add another nine hours:

```sh
python asmr.py train-codec pcm48 runs/money48-grid-off.pt --resume --architecture hq --structure-only --seconds 6 --batch 2 --phase-weight 2 --grid-weight 0 --minutes 540 --every 10000 --validation-minutes 30
```

Listen to the paired native output and reference:

```sh
mpv runs/money48-grid-off-samples/step-102192.reference.wav runs/money48-grid-off-samples/step-102192.wav
```

The second GAN refinement was launched with the following settings and
stopped gracefully when the owner judged further progress minimal:

```sh
python asmr.py refine-codec pcm48 runs/money48-v2-gan.pt --codec runs/money48-grid-off.pt --deterministic --seconds 6 --batch 1 --minutes 300 --warmup 200 --lr 5e-5 --adv-weight 1 --fm-weight 10 --every 2000
```

This uses all 13 fidelity critics, width 96, FP32 and discriminator
updates every fourth generator update after warmup. Batch 1 and reduced
critic update frequency are explicit computational compromises; the
waveform codec geometry is not reduced. Feature matching 10 is below the
fidelity default 20, an optimization balance, not a proven optimum.
The encoder and stochastic noise modules stay frozen; the source phase
and grid weights are inherited. Decoder-only refinement cannot reliably
recover information absent from the encoded representation. Listen before
selecting a checkpoint, since adversarial perceptual improvement can
coexist with regression in waveform metrics.

### Corrected hierarchical flow baseline

For a new immutable codec and new cache only (the paths below already exist
on the research workstation):

```sh
cp -n runs/money48-v2-gan.pt runs/codec48-v2-frozen.pt
python asmr.py prepare pcm48 lat48-v2 --codec runs/codec48-v2-frozen.pt --diagnostic-codec
python hierarchical_prior.py train lat48-v2 runs/hier48-v2.pt --codec runs/codec48-v2-frozen.pt --detail-patch 1 --detail-width 512 --batch 1 --minutes 45 --every 2000
```

Verify the frozen copy if it already exists: `cp -n` does not overwrite
it. The preparation flag is an explicit acknowledgement of deterministic
codec training, not permission to bypass identity/split checks. Do not
reuse an older cache with a different codec hash, even when only the
decoder changed. Cache preparation took about 7.4 minutes in this run.

For the ongoing five-hour experiment, the initial 45 minutes reached
37,133 updates, and the continuation command was:

```sh
python hierarchical_prior.py train lat48-v2 runs/hier48-v2.pt --codec runs/codec48-v2-frozen.pt --detail-patch 1 --detail-width 512 --batch 1 --minutes 255 --every 5000 --resume
```

`--minutes` is additional time per invocation. Resume requires matching
geometry, cache, seed and batch; leave the learning rate unchanged for a
controlled continuation. It restores optimizer, EMA and RNG state.
Ctrl+C once requests a graceful stop/save; allow the process to return
before starting another writer. The hierarchy currently logs training
scalars every 20 updates and prints only on preview/save boundaries
(every N updates or about five minutes). A silent terminal is not
necessarily stuck; use `nvidia-smi -l 2` or TensorBoard.

```sh
tensorboard --logdir runs/tensorboard --port 6006
python training_report.py --publish --metrics-only
python hierarchical_prior.py generate runs/hier48-v2.pt hier48-v2-5h.wav --codec runs/codec48-v2-frozen.pt --seconds 300 --steps 64 --seed 20
mpv hier48-v2-5h.wav
```

Generation uses EMA weights, Heun sampling (two velocity evaluations
per nominal step), 60.07 s windows and a roughly 20 s known-prefix
overlap. It is conditional continuation, not an explicit multi-minute
session memory. Use more than one seed (e.g. 20 and 1000). Training uses
a single random flow time/noise sample per branch per update, not 64
solver iterations; iterative sampling cost is an inference expense.

**Important rank correction:** the original packed 48 kHz detail model
used patch 4, input/output 1536 and hidden width 256. A fixed linear
velocity head cannot span that output space, leaving a fixed component
of initial noise outside its range (modulo projection and affine bias).
Increasing training time alone cannot fix that restriction. The current
patch 1, input/output 384, width 512 model removes this particular
architectural rank ceiling; it does not guarantee that learned weights
achieve full effective rank. The coarse transformer remains width 256,
rank 64, eight layers per branch, approximately 51.85M total parameters.
Old broken geometry can be loaded for historical generation but not
resumed as the corrected model.

The PCA basis is fit on normalized training latents only; each event
block is 64 packed frames (1.365 s) or 24,576 coordinates. The scaffold
explains 26.5% of fitted normalized variance in the v2 experiment.
Orthogonally projected residual detail represents the rest, including
potentially meaningful structure as well as fine acoustics. PCA is not
a learned action tokenizer. Compare intact versus reversed unknown
scaffolds on identical held-out noise and masks, not raw losses across
different codec representations.

### Next bounded experiment: joint global-local autoregression

The non-diffusion model already exists in `multirate_transformer.py`.
Use the current frozen codec/cache to avoid confounding a codec change
with a prior change. Its global stream advances once per packed block,
predicts the next 128-coordinate slow vector with a Gaussian mixture,
and passes its state and sampled slow vector to the local stream.
The local stream emits sixteen 16-coordinate fast vectors sequentially,
then the completed packed block returns to global history. Both losses
are jointly optimized. The categorical mixture index is shared across
each predicted vector; conditional covariance within a component is
diagonal. This is not a discrete codec.

A proposed full-corpus pilot, **not yet benchmarked or run at this
geometry**, starts with a shorter context to test acoustic learning
without paying the full long-context cost immediately:

```sh
python multirate_transformer.py train lat48-v2 runs/multirate48-v2-pilot --codec runs/codec48-v2-frozen.pt --latent-cache --context 512 --width 192 --layers 4 --local-width 96 --local-layers 2 --components 8 --batch 1 --val-clips 4 --minutes 60 --every 2000
python multirate_transformer.py generate runs/multirate48-v2-pilot/transformer.pt multirate48-v2-pilot.wav --codec runs/codec48-v2-frozen.pt --seconds 10 --seed 20
```

512 global positions cover 10.92 s, not enough to test minutes-scale
behavior. Scale separately to 2816 positions (60.07 s) after a measured
memory/throughput and audio check; changing context requires a new
compatible run. The local autoregressive generator still samples at
750 steps per audio second, so real-time generation is not established.
Do not infer efficiency from parameter count alone. Evaluate GPU-hours,
held-out likelihood, teacher-forced conditional behavior and free
generation. If this pilot fails, distinguish insufficient model
capacity, short context, distribution-head limitations and autoregressive
error accumulation before rejecting the general multirate factorization.
A separate slowly updated nonlinear behavioral representation remains
research, not an existing feature of this implementation.

### What to measure next

Compare source vs codec first, then codec vs freely generated sound;
otherwise a clearer decoder can expose a prior's errors rather than
cure them. Use fixed and rotating examples, several seeds, unchanged
playback gain and multi-minute listening. Distinguish genuinely natural
quietness from underactivity; source recordings can contain near-constant
breathing/fiddling and other subtle events, while initiation and maintenance
may require periods of restraint. Do not impose event-density targets
or manually amplify latent variation based on one sample.

See [the research update](RESEARCH.md#11-native-rate-findings-and-next-research-questions-december-2026)
and [the historical numerical record](RESEARCH-HISTORY.md) for current
findings. The full-corpus prior remains the dominant perceptual limitation;
the comparative efficiency and eventual quality of the new autoregressive
model are open questions.


### Native conditional slow/fast flow (2026-12-02)

The completed PCA hierarchy (234876 updates) remains grainy; real-PCA
oracle detail is still degraded. The one-hour global-local GMM pilot
(155377 updates) produced severe intermittent noise despite improving
teacher-forced likelihood. Fast full/history-only mean MSE was
.17885/.18071, so the added current slow conditioning improved MSE only
about 1%. Neither result establishes a fundamental codec capacity limit.

`native_multirate_flow.py` is a new independent prior with no PCA:
a structural flow predicts 128 slow coordinates, then a conditional
flow jointly generates all 256 packed fast coordinates per frame.
A shared fast-time convolution explicitly sees adjacent 750 Hz subframes;
full-rank input/output paths remain intact. Each branch has its own
coordinate-averaged velocity loss. No GMM independence assumption or
fast-frame autoregressive rollout. Clean slow conditioning during training
is an intentional factorization; generated slow guides may still be
out of distribution. No change to codec, latents, source or existing prior.
This is an architectural hypothesis, not a demonstrated fidelity fix.

```sh
python -m unittest discover -s tests -p test_native_multirate_flow.py
python native_multirate_flow.py train lat48-v2 runs/nativeflow48.pt --codec runs/codec48-v2-frozen.pt --context 512 --batch 2 --minutes 45 --every 4000
python native_multirate_flow.py generate runs/nativeflow48.pt nativeflow48.wav --codec runs/codec48-v2-frozen.pt --seconds 10 --steps 64 --seed 20
```

The 512-frame context is 10.92 s; slow/fast widths 256/384, four
layers each. Fixed diverse held-out previews compare codec-only,
zero-fast ablation, real-slow generated-fast and free generation.
The oracle uses the actual slow codec coordinates instead of the PCA
scaffold. Inspect `runs/nativeflow48-samples/clip-01` (and clips 02/03)
for these WAVs at validation boundaries. Live ETA, TensorBoard, atomic
resume checkpoints and opt-in numeric telemetry are integrated.
Resume with identical arguments and `--resume`; the time budget is
additional. Do not extend to long-context/multi-day training until
short clips and real-slow conditional rendering demonstrate useful
fidelity. Syntax checked remotely; full CUDA and perceptual tests pending.


### Fresh progressive codec (December 2026)

The previous parallel dual-rate codec reconstructed well but did not
enforce a standalone structural representation. Both streams could
carry essential acoustic content, making priors expensive and difficult
to train. The new codec begins from **random weights**; no old checkpoint
is used. It reuses only tested low-level PQMF/convolution and fidelity
loss building blocks.

```sh
python -m unittest discover -s tests -p test_progressive_codec.py
python progressive_codec.py base pcm48 runs/progressive48-base.pt --minutes 120 --every 2000
```

The standalone native-rate core has hop 512, 64 latent coordinates,
93.75 frames/s, 6000 coordinates/s, width 96. No enhancement modules
exist during base training. Its signed linear stereo subband synthesis
does not use the old final tanh or independent waveform noise path.
All existing fidelity-v3 reconstruction terms remain in use. A modest
fixed-variance latent noise channel (sigma up to .08, mixed clean
examples, 10000-update ramp) and .002 times half the latent mean square
encourage bounded, robust latents. These are initial experimental
regularization values, not a calibrated bitrate or entropy guarantee.
The validation panel measures clean and perturbed reconstructions.

Do not add the fast branch until core audio is independently convincing
and a small prior probe establishes useful learnability. Resume base with
the same arguments plus `--resume`; minutes are additional. The three
held-out preview folders contain reference, step and perturbed WAVs.
Telemetry is opt-in and numeric only, as before.

When the base is accepted, use a separate frozen source checkpoint:

```sh
cp -n runs/progressive48-base.pt runs/progressive48-base-frozen.pt
python progressive_codec.py enhance pcm48 runs/progressive48-full.pt --base runs/progressive48-base-frozen.pt --minutes 120 --every 2000
```

The base remains bitwise unchanged in the enhancement checkpoint. The
new encoder sees x minus the exact core reconstruction, with slow
conditioning. Default fast stride 64, 8 coordinates at 750 Hz (6000/s);
`--fast-dim` may be increased in a new fork if necessary, not during
resume. Fast codes modify decoder features at all five synthesis
resolutions, including the earliest structural features; subsequent
frozen synthesis blocks propagate these corrections. The final output
is not a sum of independently synthesized waveforms. A zero fast
stream is an exact identity in the correction modules. No fixed
frequency split, clipping, waveform smoothing or noise suppression is
introduced. The enhancement phase optimizes full-band fidelity with
only enhancement parameters trainable, verifies core identity at every
checkpoint, and retains the core-only output for comparison.

The standard `asmr.py prepare ... --codec ... --diagnostic-codec`
cache path can load progressive checkpoints. The core-only model can
be tested using the ordinary DiT prior; the enhanced model can use
the native multirate flow with its automatically detected geometry.
Old priors are not compatible with the new latents. Legacy adversarial
refinement is not yet adapted to this decoder; do not invoke it.
This is a new architecture and training schedule, not a measured
quality improvement yet.
