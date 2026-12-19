# WORLD-ASMR: behavioral session planning, custom binaural synthesis

**Independent implementation.** The failed higher-rate custom codec is not used. This is a research-informed engineering prototype, not evidence of achieved ASMR quality or a claim of AGI. The intent is exceptionally high resemblance to authorized training recordings, with new sessions rather than copied audio. Train on recordings you have permission to use; do not pass synthesized material off as the real artist's performance.

[Architecture diagram](WORLD_ASMR.svg)

## Why this instead of a new codec?

Retain a proven single-stream continuous architecture, RAVE v2.4, trained from random weights on the actual artist corpus (or reuse a satisfactory, provenance-compatible custom RAVE checkpoint). Use the **full** latent API, not default truncated PCA; do not normalize, denoise, mono-convert or add pitch/EQ/reverb effects to the waveform. Output 48 kHz stereo float PCM WAV. MP3 input is lossy; no model can restore information that was never available.

- 48 kHz / 2048 samples per latent frame = 23.4375 Hz; a 128-dimensional export is 3,000 coordinates/sec, versus the previous reported ~18,000. Actual export dimension/hop are validated. Raw latents are cached as float32 (~43 MB per hour for 128 channels); normalization is fitted on training files only; no channels are thrown out.
- Every **2 seconds** (0.5 Hz), extract frozen BEATs features from a contextual four-second window, plus 40 measured descriptors from the **original stereo**: amplitude, transients, envelope, mid/side, band energy, interaural band levels/coherence, rough delay, and stereo movement. Only the teacher embedding is reduced using train-only PCA to up to 48 features. The teacher can explicitly be omitted (--physical-only), a weaker fallback. It is not a renderer.
- Every **16 seconds** (0.0625 Hz), summarize event states with mean, variability (standard deviation), and temporal trend. Train a bidirectional continuous flow planner at this rate. A 60-minute session is at most 225 macro states.
- The 0.5 Hz event flow attends to its entire macro outline and generates all event states jointly, up to 1,800 events for one hour. Session planning is not autoregressive extrapolation from milliseconds. Alongside most intact recordings, randomized macro-aligned crops and masked interval inpainting teach variable-duration planning and long-range context.
- **Default source-outline variation:** start the two planning flows partway along their noise-to-data path from a deliberately corrupted, coarse, training-only behavioral outline. Default variation = 0.55 (55% noise mixture coefficient), minimum 0.45, 1 = pure Gaussian / unconditional. No waveform or codec latents from an anchor are passed to the renderer. Reject durations longer than all training files by default; opt-in --allow-longer-than-training enables the unsupported unconditional extrapolation. This is inspired by partially noised generative editing, not claimed to be a proven ASMR method.
- Renderer: continuous flow-matching network with local depthwise convolutions, attention over ~21.85-second / 512-frame latent windows, multi-lag transition weighting in its latent flow loss, per-frame event conditioning, and cross-attention to the **full-session macro memory**. 128 frames of prior generated acoustic context are fixed during subsequent inpainting windows. Only new frames are appended; no repeated audio blends or source waveform retrieval. EMA weights are used for sampling. Decode with receptive-field padding and trim each block, preserving L/R.
- Listener reward: local player records explicit positive tingles and explicit no-effect marks with playback time and receptive state. Delayed 0–10, 10–30, 30–60-second plan features predict feedback. Missing presses are NOT negatives. Logistic model uses balanced and regularized targets, groups distinct audio hashes and shared source outlines for validation, and only activates after explicit examples from >=4 independent source groups (>=2 generated groups), >=12 marks per class, and both combined and generated-only grouped heldout AUC >=0.60. Rerank up to 16 candidate behavioral plans, then synthesize only the selected plan; a small out-of-distribution penalty and 15% exploration to limit reward exploitation. No online modification of codec or acoustic weights. This is preference-guided sampling, not end-to-end RL.

The behavior/model factorization is inspired by [AudioLM](https://arxiv.org/abs/2209.03143), [SoundStorm](https://arxiv.org/abs/2305.09636), and [H-JEPA](https://arxiv.org/abs/2610.06805) (visual tasks, not a demonstrated ASMR solution). [BEATs](https://proceedings.mlr.press/v202/chen23ag.html) supplies semantic representation only; [Flow Matching](https://arxiv.org/abs/2210.02747) is the continuous generative objective. A [binaural synthesis study](https://www.mdpi.com/2076-3417/14/8/3385) motivates explicitly checking interaural phase differences, and [Tango 2](https://ai.meta.com/research/publications/tango-2-aligning-diffusion-based-text-to-audio-generations-through-direct-preference-optimization/) demonstrates preference optimization in a different audio domain, not ASMR. The [RAVE paper](https://arxiv.org/abs/2111.05011) supports its original two-stage codec design. The [RAVE 2.4 full latent API](https://acids-rave.readthedocs.io/en/latest/reference/scripted_model/) is required. Partial-noise outline variation is an application of the principle behind [SDEdit](https://arxiv.org/abs/2108.01073) to behavioral generation, not direct reuse of its image algorithm.

## Setup

Linux, Python 3.10–3.12, FFmpeg/ffprobe, NumPy, SciPy, CUDA-compatible PyTorch and matching torchaudio; the stock codec requires official RAVE 2.4 or newer with the documented API. Install in environments compatible with your CUDA setup; RTX 3090 supports BF16. The toolkit itself is ordinary Python and does not require the old fork's codec code. Use the [official RAVE installation guide](https://github.com/acids-ircam/RAVE) and verify rave --help. If RAVE training conflicts with the renderer environment, export .ts in the former and use it in the latter. Only load trusted checkpoint files. All paths below are examples; replace them. Keep data, checkpoint, export, feedback and cache paths outside the Git checkout.

    git switch world-asmr
    python -m pip install numpy scipy
    python -m world_asmr.smoke
    export DATA=/path/to/authorized/artist_mp3s WORK=/path/to/new/world_asmr_run
    python -m world_asmr.data split "$DATA" "$WORK/split"

Split uses whole recordings, excludes exact duplicate file hashes, excludes mono files, creates symlinks only and makes deterministic 15% held-out set. Remove/group alternate uploads, remasters, or excerpts from the same original before splitting (different compressed hashes cannot guarantee identity). Prefer many genuinely distinct recordings spanning the artist's repertoire. If there is speech, the model has no explicit transcription/language supervision and may not produce intelligible whispered words. Recorded sound production behavior, not inferred mental intentions, is the target.

### Stage 1: custom codec (maximum 120 hours target; skip retraining if you have a satisfactory compatible custom codec)

Run stock RAVE v2, joint stereo, 48 kHz, no normalization. Either preprocess (more disk, faster training) or pass train folder as raw --db_path. The split's held-out files never enter this training, including stock RAVE's internal validation. Add only mute augmentation for silence, per upstream recommendations.

    rave preprocess --input_path "$WORK/split/train" --output_path "$WORK/rave_db" --channels 2 --sampling_rate 48000
    rave train --config v2 --stereo --normalize none --augment mute --override "SAMPLING_RATE=48000" --override "PHASE_1_DURATION=60000" --name codec_startup --db_path "$WORK/rave_db" --out_path "$WORK/codec_smoke" --device cuda:0 --batch 4 --smoke_test --max_steps 10
    timeout --signal=INT --kill-after=10m 7190m rave train --config v2 --stereo --normalize none --augment mute --override "SAMPLING_RATE=48000" --override "PHASE_1_DURATION=60000" --name artist48k_world --db_path "$WORK/rave_db" --out_path "$WORK/rave" --device cuda:0 --batch 4 --save_every 5000 --val_every 2500 --max_steps 6000000

The 10-step stock smoke check is a startup check, not a quality experiment. **Schedule decision:** 60k pre-adversarial steps is a cautious initial engineering setting, NOT a measured optimum. Actual throughput varies widely and stereo v2 may need batch 2 on the 3090. In the first hour of the actual run, confirm that 60k is reached with enough of the 120-hour budget left for adversarial fine-tuning. If phase 2 is not happening in time, use the official resume option --config adv_at_start only after reconstruction is plausible (or stop if it is not); consult RAVE's version-specific config. Do not train a second giant codec or silently extend the budget. RAVE logs step units, not hours. Save exact final checkpoint, use the interrupt checkpoint if time cap stopped training. See [RAVE CLI](https://acids-rave.readthedocs.io/en/latest/reference/cli/) and [run folders](https://acids-rave.readthedocs.io/en/latest/reference/runs/).

    rave export --run /path/to/exact/final-or-interrupt.ckpt --no_pca --out_path "$WORK/export"
    export CODEC=/path/to/actual/export.ts
    python -m world_asmr.codec_check --manifest "$WORK/split/manifest.json" --codec "$CODEC" --out "$WORK/codec_preview" --seconds 60

**Mandatory quick headphone gate:** compare original.wav and reconstruction.wav. If spatial motion, quiet texture and transient detail are not close enough, STOP. No downstream generator can repair a bad decoder. Do not judge by loudness-normalized samples or waveform MSE alone. The script reports original-amplitude and stereo diagnostics, including paired frequency-band interaural phase difference and chunk-boundary latent consistency; it is not a guarantee of ASMR. Choose a representative held-out portion with --id and --offset if the start is unrepresentative. Use matching source split if reusing a trained RAVE checkpoint; don't call previously seen recordings held-out.

### Stage 2: teacher cache and two planner runs

Get the official **non-finetuned** BEATs iteration 3+ (AS2M) checkpoint from [Microsoft's BEATs README](https://github.com/microsoft/unilm/tree/master/beats). Use the BEATs folder including BEATs.py and its supporting modules, and install its dependencies (matching torchaudio). Use the official checkpoint, not an unknown pickle. Cache on fast local storage. Temporary source decode uses ~1.38 GB per hour of audio, one recording at a time; RAVE preprocessing requires additional space. The cache hashes codec, teacher checkpoint/code, split manifest, and each completed latent/plan file; rerun with same inputs resumes completed recordings. Store teacher/codec paths and code revisions separately.

    python -m world_asmr.data prepare --manifest "$WORK/split/manifest.json" --codec "$CODEC" --beats-code /path/to/unilm/beats --beats-weights /path/to/BEATs_iter3plus_AS2M.pt --out "$WORK/cache"
    python -m world_asmr.bundle preview --cache "$WORK/cache" --codec "$CODEC" --out "$WORK/models"

The bundle trains macro for 6h, event for 6h, and renderer for 4h (all cumulative), then generates held-out oracle and fully generated previews. These are the first useful checkpoints of the final run, NOT throwaway experiments. The oracle uses the held-out recording's behavior features but generates new acoustics. If oracle is coherent but free plan is not, the planning path is implicated. If neither works despite good codec reconstruction, the renderer is implicated. Do not confuse a loss number with heard quality. Short early previews may be rough; don't demand finished fidelity after four hours, but reject silence, NaNs, massive artifacts, or obviously broken stereo. If OOM, retry with --renderer-batch 2. Output checkpoints resume by default in bundle; keep the same dataset and architecture.

### Stage 3: ultimate run (renderer maximum 168 cumulative hours, INCLUDING 4-hour preview)

    python -m world_asmr.bundle final --cache "$WORK/cache" --codec "$CODEC" --out "$WORK/models"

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

    python -m world_asmr.run generate --cache "$WORK/cache" --codec "$CODEC" --macro "$WORK/models/macro.pt" --event "$WORK/models/event.pt" --renderer "$WORK/models/render.pt" --seconds 1800 --variation 0.55 --seed 42 --out "$WORK/session42.wav"
    python -m world_asmr.audit --cache "$WORK/cache" "$WORK/session42.wav"
    python -m world_asmr.feedback listen "$WORK/session42.wav" --logs "$WORK/feedback"

Open http://127.0.0.1:8765 on the machine (use local browser or SSH port forwarding). Listen to different generations with different seeds, mark actual tingles or explicit no-effect; first minute of continuous normal-speed listening isn't scored; seeking resets that interval. If not receptive, indicate it (excluded from fitting). The feedback loop has no internet telemetry. A float WAV may not play in every browser; use a compatible browser. Keep original sidecar filenames intact. At least four distinct source-outline/unconditional-session groups (including two generated groups) and a minimum of 12 distinct explicit marks per class are required; more is better. Variations of one source are one group, not independent examples. You can also mark tingles on original training recordings (never held-out) using the following command; the reward must still validate on generated examples before activation. Fit only after those marks; the reward refuses to activate if it fails grouped validation.

    python -m world_asmr.feedback listen-reference --cache "$WORK/cache" --id TRAINING_RECORDING_ID --logs "$WORK/feedback"
    python -m world_asmr.feedback fit --logs "$WORK/feedback" --out "$WORK/reward1.npz"
    python -m world_asmr.run generate --cache "$WORK/cache" --codec "$CODEC" --macro "$WORK/models/macro.pt" --event "$WORK/models/event.pt" --renderer "$WORK/models/render.pt" --seconds 1800 --seed 43 --variation 0.55 --reward "$WORK/reward1.npz" --candidates 8 --out "$WORK/session43.wav"

An unvalidated model should not be used for reranking. Keep a fraction of unranked sessions as real listening controls. Reward AUC is predictive, not causal or a promise of stronger tingles. The audit compares nearest training behavioral windows to a held-out baseline and can flag suspiciously similar plans, but cannot prove audio novelty; verify generated samples, avoid near-duplicates and do not misrepresent synthesized content.

## Validation status

Implemented and CPU integration-tested using PyTorch 2.8 CPU and synthetic stereo PCM + deliberately low-quality mock TorchScript codec: split/dedup, data extraction, three flow training stages, optimizer/EMA checkpoint resume, plan anchor variation, grouped synthetic reward fitting, paired phase identity, listener HTTP exposure and range checks, full-width 1,800-state planning and 225-state macro context, generation, reconstruction, oracle, overlap, preference math. This tests wiring only. Real RAVE export, BEATs inference, NVIDIA CUDA throughput, artistic resemblance, and human ASMR response have **not** been validated here. The configured networks total ~23.0M parameters (macro 2.03M, event 5.05M, renderer 15.95M) at full 88-dimensional event features and 128-dimensional acoustic latents. This is parameter count, not a memory or throughput benchmark. The codec preview and actual renderer preview are required before spending most of the GPU week. The project cannot guarantee 99% identity, faithful speech, or superior tingles. High quality depends on original stereo recordings and the codec gate above.
