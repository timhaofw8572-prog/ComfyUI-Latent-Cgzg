# H3-Latent-Reference-Continued / Sampling Supervision (experimental alpha)

Node ID: `CgzgH3SamplingSupervision`. Category: `Cgzg/H3`.

Install into the existing v0.6.0-alpha_savefix_full plugin: overwrite root `__init__.py`, add the `h3_samplingsupervision/` folder, leave `h3/` and `ltx25/` unchanged. Restart ComfyUI.

## Connections

- `current_latent`: native joint H3 AV latent (before old Continued/Masked nodes); the same latent also goes to T8 DualClockSampler `av_latent` if used.
- `continued_latent`: corresponding pass's previous saved H3 AV latent, same spatial size and batch.
- `sampler`: T8 DualClockSampler's SAMPLER output (dual_clock_euler) or KSamplerSelect `euler` output.
- output `latent` -> SamplerCustomAdvanced `latent_image`.
- output `sampler` -> SamplerCustomAdvanced `sampler`.
- original SIGMAS -> SamplerCustomAdvanced `sigmas` directly. No duplicate SIGMAS socket is needed: the wrapper receives actual runtime sigmas.
- original noise and guider stay connected. For T8, feed its patched MODEL output into BasicGuider (or through any existing compatible model-only patches, then BasicGuider). Keep conditioning unchanged.
- `trim_frames` -> existing trim logic; trim 39 after the last relevant decode, not before refinement.

For 124 frames: overlap=39 -> video cells=12, audio cells=65; output stays 124 frames. Final new portion=85 frames. Use separate wrappers with the respective history and geometry for each pass.

## Parameters

- `overlap_frames`: 39, 90, 141, ... (39+51k).
- `audio_feather_ticks`: default 8. Last 8 audio latent ticks use a cosine release; 0 makes all 65 ticks hard restored at overlap=39.
- `refresh_strength`: default 1.0. Scales intermediate projection, not final video restoration. 0 is an endpoint-only experiment, not a no-continuation baseline. For baseline bypass node entirely. Compare 1.0 / 0.5 / 0.0 with fixed seed and settings, only first pass initially.

## Method and limits

The node returns the original current LATENT (shallow dictionary copy) and a private copy of the incoming KSAMPLER. It does not install a continuation noise_mask or touch CONDITIONING. Existing nontrivial masks intersecting the protected prefix are rejected; masks elsewhere are preserved. Before each Euler model evaluation, replace the overlap in the live packed state with the history normalized by the active H3 model and noised with the actual sampler noise. T8 uses its audio clock; native Euler uses its own carried latent coordinate. The original solver, derivative and schedule are retained. Final video prefix is restored in sampler coordinates at sigma=0, and the final callback x0 prefix is also restored. Audio feathering intentionally relaxes the audio tail. Model latent in/out conversions can introduce normal floating-point rounding; this is not a pixel-level equality guarantee.

Supports joint H3 AV with standard Euler or T8 dual_clock_euler only, descending flow sigma schedule ending at 0, including partial starts. Other samplers, old overlap masks, nonmatching latent geometry and missing required T8 metadata fail explicitly. Do not pass the wrapped sampler through a downstream sampler rebinding/recreation node. No new package dependency or global patch. Existing plugin H3 utilities are reused. The same conditioning reference video must be aligned to history.

Validated by syntax compilation and CPU mock tests (16 runs; full/partial starts, two Euler variants, two feather and strength values, correct clock/prefix, callback output, unchanged future when fake model is independent of history, rejected conflicting mask/invalid schedule). Actual ComfyUI 0.48.1 / H3 / T8 runtime and motion quality have NOT been tested. Public T8 main implementation and ComfyUI sampler API were inspected; the exact local T8 revision may differ. This is experimental, not a guarantee of improved action following.

Upstream interface references:
- https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/main/h3_t8/sampling.py
- https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/samplers.py
- https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_sampling.py
- https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_base.py
