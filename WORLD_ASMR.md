# WORLD-ASMR: behavioral session planning, custom binaural synthesis

**Independent implementation.** The failed higher-rate custom codec is not used. This is a research-informed engineering prototype, not evidence of achieved ASMR quality or a claim of AGI. The intent is exceptionally high resemblance to authorized training recordings, with new sessions rather than copied audio. Train on recordings you have permission to use; do not pass synthesized material off as the real artist's performance.

[Architecture diagram](WORLD_ASMR.svg) · [Owner-led consolidated specification and research](WORLD_ASMR_OVERVIEW.md) · [Research memo](WORLD_ASMR_RESEARCH.md)

## Why this instead of a new codec?

Retain a proven single-stream continuous architecture, RAVE v2.4, trained from random weights on the actual artist corpus (or reuse a satisfactory, provenance-compatible custom RAVE checkpoint). Use the **full** latent API, not default truncated PCA; do not normalize, denoise, mono-convert or add pitch/EQ/reverb effects to the waveform. Output 48 kHz stereo float PCM WAV. MP3 input is lossy; no model can restore information that was never available.

- 48 kHz / 2048 samples per latent frame = 23.4375 Hz; a 128-dimensional export is 3,000 coordinates/sec, versus the previous reported ~18,000. Actual export dimension/hop are validated. Raw latents are cached as float32 (~43 MB per hour for 128 channels); normalization is fitted on training files only; no channels are thrown out.
- Every **2 seconds** (0.5 Hz), extract frozen BEATs features from a contextual four-second window, plus 40 measured descriptors from the **original stereo**: amplitude, transients, envelope, mid/side, band energy, interaural band levels/coherence, rough delay, and stereo movement. Only the teacher embedding is reduced using train-only PCA to up to 48 features. The teacher can explicitly be omitted (--physical-only), a weaker fallback. It is not a renderer.
- **Custom-codec texture bridge:** append up to 32 train-only PCA coordinates of each 2-second interval’s normalized full RAVE latent mean, log1p standard deviation, motion (log1p mean absolute difference), and slope. At most 120 plan coordinates/event, just 16 added coordinates/sec. The renderer still receives and generates every raw latent channel; the bridge never replaces the raw codec or adds high-rate payload. This helps distinguish artist-specific textures that BEATs may treat as semantically equivalent.
- Every **16 seconds** (0.0625 Hz), summarize event states with mean, variability (standard deviation), and temporal trend. Train a bidirectional continuous flow planner at this rate. A 60-minute session is at most 225 macro states.
- The 0.5 Hz event flow attends to its entire macro outline and generates all event states jointly, up to 1,800 events for one hour. Session planning is not autoregressive extrapolation from milliseconds. Alongside most intact recordings, randomized macro-aligned crops and masked interval inpainting teach variable-duration planning and long-range context.
- **Default source-outline variation:** start the two planning flows partway along their noise-to-data path from a deliberately corrupted, coarse, training-only behavioral outline. Default variation = 0.55 (55% noise mixture coefficient), minimum 0.45, 1 = pure Gaussian / unconditional. No waveform or codec latents from an anchor are passed to the renderer. Reject durations longer than all training files by default; opt-in --allow-longer-than-training enables the unsupported unconditional extrapolation. This is inspired by partially noised generative editing, not claimed to be a proven ASMR method.
- Renderer: continuous flow-matching network with local depthwise convolutions, attention over ~21.85-second / 512-frame latent windows, multi-lag transition weighting in its latent flow loss, per-frame event conditioning, and cross-attention to the **full-session macro memory**. 128 frames of prior generated acoustic context are fixed during subsequent inpainting windows. Only new frames are appended; no repeated audio blends or source waveform retrieval. EMA weights are used for sampling. Decode with receptive-field padding and trim each block, preserving L/R.
- Listener reward: local player records explicit positive tingles and explicit no-effect marks with playback time and receptive state. Delayed 0–10, 10–30, 30–60-second plan features predict feedback. Missing presses are NOT negatives. Logistic model uses balanced and regularized targets, weights independent source groups equally and groups distinct audio hashes and shared source outlines for validation, and only activates after explicit examples from >=4 independent source groups (>=2 generated groups supporting each class), >=12 marks per class, and both combined and generated-only grouped heldout AUC >=0.60. Rerank up to 16 candidate behavioral plans, then synthesize only the selected plan; a small out-of-distribution penalty and 15% exploration to limit reward exploitation. No online modification of codec or acoustic weights. This is preference-guided sampling, not end-to-end RL.

The behavior/model factorization is inspired by [AudioLM](https://arxiv.org/abs/2209.03143), [SoundStorm](https://arxiv.org/abs/2305.09636), and [H-JEPA](https://arxiv.org/abs/2610.06805) (visual tasks, not a demonstrated ASMR solution). [BEATs](https://proceedings.mlr.press/v202/chen23ag.html) supplies semantic representation only; [Flow Matching](https://arxiv.org/abs/2210.02747) is the continuous generative objective. A [binaural synthesis study](https://www.mdpi.com/2076-3417/14/8/3385) motivates explicitly checking interaural phase differences, and [Tango 2](https://ai.meta.com/research/publications/tango-2-aligning-diffusion-based-text-to-audio-generations-through-direct-preference-optimization/) demonstrates preference optimization in a different audio domain, not ASMR. The [RAVE paper](https://arxiv.org/abs/2111.05011) supports its original two-stage codec design. The [RAVE 2.4 full latent API](https://acids-rave.readthedocs.io/en/latest/reference/scripted_model/) is required. Partial-noise outline variation is an application of the principle behind [SDEdit](https://arxiv.org/abs/2108.01073) to behavioral generation, not direct reuse of its image algorithm.

## Setup

Linux, Python 3.11–3.12, FFmpeg/ffprobe, NumPy, SciPy, CUDA-compatible PyTorch and matching torchaudio; the stock codec requires official RAVE 2.4 or newer with the documented API. Install in environments compatible with your CUDA setup; RTX 3090 supports BF16. The toolkit itself is ordinary Python and does not require the old fork's codec code. Use the archived upstream v2.4.0 implementation in this repository, rather than assuming the PyPI package exposes the full-latent API. Follow the [official RAVE installation guide](https://github.com/acids-ircam/RAVE) for platform dependencies and verify rave --help. Pin compatible torch, torchaudio and torchcodec builds; the CPU integration here used torch/torchaudio 2.8 and torchcodec 0.7. If RAVE training conflicts with the renderer environment, export .ts in the former and use it in the latter. Only load trusted checkpoint files. All paths below are examples; replace them. Keep data, checkpoint, export, feedback and cache paths outside the Git checkout.

    git fetch origin
    git switch world-asmr
    git worktree add --detach /path/to/rave24 origin/archive/upstream-rave
    python -m pip install -e /path/to/rave24
    python -m pip install numpy scipy
    python -m world_asmr.smoke
    export DATA=/path/to/authorized/artist_mp3s WORK=/path/to/new/world_asmr_run
    python -m world_asmr.data split "$DATA" "$WORK/split"

Split uses whole recordings, excludes exact duplicate file hashes, excludes mono files, creates symlinks only and makes deterministic 15% held-out set. Prefer to group alternate uploads, remasters, or excerpts from the same original before splitting (different compressed hashes cannot guarantee identity). Optional: append --group-fingerprints to split on a fresh output directory; this uses FFmpeg Chromaprint to conservatively group candidate alternate encodes using the first 300 seconds, never delete them. Inspect the fingerprint_matches.json report; the music-oriented fingerprint is not guaranteed reliable on ASMR and misses many excerpts. Keep known duplicates together manually. Prefer many genuinely distinct recordings spanning the artist's repertoire. If there is speech, the model has no explicit transcription/language supervision and may not produce intelligible whispered words. Recorded sound production behavior, not inferred mental intentions, is the target.

### Stage 1: custom codec (maximum 120 hours target; skip retraining if you have a satisfactory compatible custom codec)

Run stock RAVE v2, joint stereo, 48 kHz, no normalization. Either preprocess (more disk, faster training) or pass train folder as raw --db_path. The split's held-out files never enter this training, including stock RAVE's internal validation. Add only mute augmentation for silence, per upstream recommendations.

    rave preprocess --input_path "$WORK/split/train" --output_path "$WORK/rave_db" --channels 2 --sampling_rate 48000
    python -m world_asmr.codec_train --db "$WORK/rave_db" --out "$WORK/rave_budget" --device cuda:0 --hours 120 --batch 4

The budget controller preserves its first 500 real training updates as part of the final run. It measures early throughput, sets the phase-1 boundary to approximately 40% of the 120-hour budget (at least the stock 20k beta warmup), then resumes the **same** checkpoint for the remaining time. It uses stock RAVE v2 with stereo, 48 kHz, no normalization and mute augmentation. A deliberately conservative estimate includes startup/checkpoint overhead; adversarial batches may be slower. If calibration predicts too little time for two phases, it stops instead of wasting days. If the very first launch runs out of memory before producing a checkpoint, retry a new budget directory with batch 2. The optional --phase1-batches is for a deliberate override after inspecting calibration. Do not change the batch or data mid-resume. The controller accounts for elapsed child training, including setup and bounded shutdown; it stores its report, exact checkpoint path and SHA in codec_budget.json. Export that exact checkpoint (not a guessed run directory), check the adversarial-phase flag, and listen before continuing. The controller has been tested against synthetic CLI checkpoints, not a real five-day training run.

    rave export --run /path/to/exact/final-or-interrupt.ckpt --no_pca --out_path "$WORK/export"
    export CODEC=/path/to/actual/export.ts
    python -m world_asmr.codec_check --manifest "$WORK/split/manifest.json" --codec "$CODEC" --out "$WORK/codec_preview" --seconds 60

**Mandatory quick headphone gate:** compare original.wav and reconstruction.wav. If spatial motion, quiet texture and transient detail are not close enough, STOP. No downstream generator can repair a bad decoder. Do not judge by loudness-normalized samples or waveform MSE alone. The script reports original-amplitude and stereo diagnostics, including paired frequency-band interaural phase difference and chunk-boundary latent consistency; it is not a guarantee of ASMR. Choose a representative held-out portion with --id and --offset if the start is unrepresentative. Use matching source split if reusing a trained RAVE checkpoint; don't call previously seen recordings held-out.

### Stage 2: teacher cache and two planner runs

Get the official **non-finetuned** BEATs iteration 3+ (AS2M) checkpoint from [Microsoft's BEATs README](https://github.com/microsoft/unilm/tree/master/beats). Use the BEATs folder including BEATs.py and its supporting modules, and install its dependencies (matching torchaudio). Use the official checkpoint, not an unknown pickle. Cache on fast local storage. Temporary source decode uses ~1.38 GB per hour of audio, one recording at a time; RAVE preprocessing requires additional space. The cache hashes codec, teacher checkpoint/code, split manifest, and each completed latent/plan file; rerun with same inputs resumes completed recordings. Store teacher/codec paths and code revisions separately.

    python -m world_asmr.data prepare --manifest "$WORK/split/manifest.json" --codec "$CODEC" --beats-code /path/to/unilm/beats --beats-weights /path/to/BEATs_iter3plus_AS2M.pt --out "$WORK/cache"
    python -m world_asmr.texture --cache "$WORK/cache" --out "$WORK/cache_texture"
    export ACTIVE_CACHE="$WORK/cache_texture" MODELS="$WORK/models_texture"
    python -m world_asmr.bundle preview --cache "$ACTIVE_CACHE" --codec "$CODEC" --out "$MODELS"

The texture upgrade is an offline pass over already cached raw latents. It does not re-encode audio or rerun BEATs; it creates a separate cache with symlinks to the original latent arrays (use --copy-latents for an independent copy). Preserve the base cache; its existing checkpoints and reward remain compatible with the base only. Use a new planner/renderer/reward with the texture cache. Before training, bundle automatically profiles one warmup and three real-size optimization steps per model on the longest available session context (BF16, actual AdamW, EMA), records peak CUDA memory and short-window timing, and reduces batch on OOM without shortening the context. The preflight is a bounded hardware check, not a fidelity experiment. Its timing is indicative, not a seven-day guarantee.

The bundle trains macro for 6h, event for 6h, and renderer for 4h (all cumulative), then generates held-out oracle and fully generated previews. These are the first useful checkpoints of the final run, NOT throwaway experiments. The oracle uses the held-out recording's behavior features but generates new acoustics. If oracle is coherent but free plan is not, the planning path is implicated. If neither works despite good codec reconstruction, the renderer is implicated. Do not confuse a loss number with heard quality. Short early previews may be rough; don't demand finished fidelity after four hours, but reject silence, NaNs, massive artifacts, or obviously broken stereo. If the auto-fit cannot accommodate event batch 1, stop and inspect the memory report rather than shortening sessions silently. Validation logs an aligned-vs-time-shifted conditioning objective (including texture-only shifts when available); a positive gap is evidence of conditional use, not proof of perceptual quality. Output checkpoints resume by default in bundle; keep the same dataset and architecture.

### Stage 3: ultimate run (renderer maximum 168 cumulative hours, INCLUDING 4-hour preview)

    python -m world_asmr.bundle final --cache "$ACTIVE_CACHE" --codec "$CODEC" --out "$MODELS"

Runs the same renderer from preview, not a restart. Saves atomic checkpoints with model, EMA, optimizer, RNG, elapsed time and data hash; logs held-out flow objective (acoustic stage includes its transition penalty); SIGINT/SIGTERM handled between steps. The GPU cap is applied between steps (validation and save add overhead); do not assume exact wall-clock zero overrun. The checkpoint timer only tracks elapsed running time since previous saved checkpoint, not time lost in an ungraceful crash. Do not parallelize GPU stages.

| Budget | Hours |
|---|---:|
| Ingest, preview, teacher/cache (estimate, monitor) | 12 |
| RAVE | 120 |
| Macro + event | 12 |
| Renderer including preview | 168 |
| Generation/listening | 12 |
| Reserve | 12 |
| Total | 336 = 14 days |

If ingest/cache or first stage overruns, reduce allotted renderer hours to stay within your total limit. Neither a target number of steps nor convergence is promised. No actual throughput was measured on an RTX 3090.

### Generate more and give feedback

    python -m world_asmr.run generate --cache "$ACTIVE_CACHE" --codec "$CODEC" --macro "$MODELS/macro.pt" --event "$MODELS/event.pt" --renderer "$MODELS/render.pt" --seconds 1800 --variation 0.55 --seed 42 --out "$WORK/session42.wav"
    python -m world_asmr.audit --cache "$ACTIVE_CACHE" "$WORK/session42.wav"
    python -m world_asmr.feedback listen "$WORK/session42.wav" --logs "$WORK/feedback"

Open http://127.0.0.1:8765 on the machine (use local browser or SSH port forwarding). Listen to different generations with different seeds, mark actual tingles or explicit no-effect; first minute of continuous normal-speed listening isn't scored; seeking resets that interval. If not receptive, indicate it (excluded from fitting). The feedback loop has no internet telemetry. A float WAV may not play in every browser; use a compatible browser. Keep original sidecar filenames intact. At least four distinct source-outline/unconditional-session groups (including at least two generated groups with each class) and a minimum of 12 distinct explicit marks per class are required; more is better. Variations of one source are one group, not independent examples. You can also mark tingles on original training recordings (never held-out) using the following command; the reward must still validate on generated examples before activation. Fit only after those marks; the reward refuses to activate if it fails grouped validation.

    python -m world_asmr.feedback listen-reference --cache "$ACTIVE_CACHE" --id TRAINING_RECORDING_ID --logs "$WORK/feedback"
    python -m world_asmr.feedback fit --logs "$WORK/feedback" --out "$WORK/reward1.npz"
    python -m world_asmr.run generate --cache "$ACTIVE_CACHE" --codec "$CODEC" --macro "$MODELS/macro.pt" --event "$MODELS/event.pt" --renderer "$MODELS/render.pt" --seconds 1800 --seed 43 --variation 0.55 --reward "$WORK/reward1.npz" --candidates 8 --out "$WORK/session43.wav"

An unvalidated model should not be used for reranking. Keep a fraction of unranked sessions as real listening controls. Reward AUC is predictive, not causal or a promise of stronger tingles. The audit additionally compares generated latent texture summaries with their aligned and time-shifted plans (before codec decoding). The audit compares nearest training behavioral windows to a held-out baseline and can flag suspiciously similar plans, but cannot prove audio novelty; verify generated samples, avoid near-duplicates and do not misrepresent synthesized content.

## Validation status

- CPU end-to-end integration with PyTorch 2.8, synthetic stereo recordings and a deliberately low-quality mock codec: baseline + upgraded texture cache, full-width 1,800-event planning, 225 macro states, model/optimizer/EMA resume, conditioning diagnostics, reward math, generation, reconstruction, oracle, overlap and player HTTP/range checks. Preflight ran with the actual architecture and synthetic cache on CPU. At 120-dimensional event features and 128-dimensional acoustic latents, the networks have 23.18M parameters total (macro 2.07M, event 5.12M, renderer 16.00M). Parameter count is not a GPU memory or throughput benchmark.
- **Real upstream API integration**: the archived RAVE 2.4.0 v2 stereo model was randomly initialized, actually TorchScript-exported with no PCA, checked for 128-dimensional raw latents, and encoded/decoded using the project's padded chunk interface. The official Microsoft BEATs architecture was randomly initialized, saved and loaded via its checkpoint API, and ran the actual resampling and 16 kHz filterbank feature extraction. Run independently with `python -m world_asmr.upstream_smoke --rave --beats-code /path/to/unilm/beats` in a compatible environment. These are dependency/shape checks, **not** a trained codec evaluation or validation of pretrained teacher weights.
- Budget scheduler and same-run resume tested using synthetic CLI checkpoints. Optional fingerprint grouping correctly grouped two differently encoded synthetic MP3s in an FFmpeg test. It remains a heuristic, not certified corpus deduplication.
- No actual artist MP3s, trained codec checkpoint, NVIDIA RTX 3090 execution, sustained GPU throughput, artist resemblance or human ASMR response were evaluated here. Actual codec listening gate and renderer preview remain mandatory. The project cannot guarantee 99% identity, faithful speech, or stronger tingles.

## Research update (2026-12-19)

[SoundStorm](https://arxiv.org/abs/2305.09636) and [NaturalSpeech 3](https://arxiv.org/abs/2403.03100) provide useful precedents for factorizing acoustic generation, but neither validates ASMR: the latter explicitly decomposes speech into content, prosody, timbre and acoustic detail. WORLD-ASMR instead uses its artist-trained raw continuous codec plus an ultra-low-rate texture summary. Hypothesis: the summary resolves texture ambiguity while preserving the stereo decoder's learned fidelity. Test aligned-vs-shifted conditioning and held-out reconstruction before interpreting any metric as progress. The original [RAVE full-latent interface](https://acids-rave.readthedocs.io/en/latest/reference/scripted_model/) was tested against the archived implementation rather than relying on a package-name assumption.


**2026-12-20 design clarification:** [RESEARCH.md §1](RESEARCH.md#1-objective-a-receptive-state-not-a-collection-of-triggers) is the authoritative owner hypothesis for personal ASMR efficacy. The current plan-only reward is a baseline, not the full initiation–maintenance model. See the [consolidated overview](WORLD_ASMR_OVERVIEW.md) for proposed separate receptive-state transition modeling, legacy listener reuse, ordered event analysis and stronger signed microtransient gate. No implementation change is implied by this note.
