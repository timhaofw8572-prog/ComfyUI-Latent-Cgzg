"""Experimental H3 external per-evaluation continuation; no continuation noise mask.

The original Euler integrator is used unchanged. A private model-call proxy
projects only the overlap onto its scheduled noisy history before each forward.
No global monkeypatches, no extra DiT calls, no VAE calls.
"""
import copy
import functools
import math

import torch
import comfy.samplers
from comfy.model_sampling import CONST
from .hybrid_phase import MODES, hard_start, NativeHardPhase
from ..h3.h3_latent_continued import H3LatentContinued

from ..h3.h3_timing import overlap_steps, validate_clip
from ..h3.h3_latent_utils import AXIS, unpack, unpack_masks, time_slice, compatible


class _PackedLayout:
    """Comfy sampler AV flat pack: batch, optional singleton, values."""
    def __init__(self, streams, lengths):
        self.shapes = {name: tuple(t.shape) for name, t in streams.items()}
        self.lengths = dict(lengths)
        self.batch = next(iter(self.shapes.values()))[0]
        self.slices = {}
        offset = 0
        for name, shape in self.shapes.items():
            size = math.prod(shape[1:])
            self.slices[name] = (offset, size)
            offset += size
        self.total = offset

    def check(self, x):
        if (not isinstance(x, torch.Tensor) or x.ndim not in (2, 3)
                or x.shape[0] != self.batch or x.shape[-1] != self.total
                or (x.ndim == 3 and x.shape[1] != 1)):
            raise ValueError(f"[Cgzg H3 Supervision] unexpected packed shape: {getattr(x, 'shape', None)}; expected B={self.batch}, values={self.total}")
        if not x.is_contiguous():
            raise ValueError("[Cgzg H3 Supervision] non-contiguous sampler state is unsupported")

    def head(self, x, name):
        offset, size = self.slices[name]
        stream = x.narrow(-1, offset, size).view(self.shapes[name])
        return time_slice(stream, AXIS[name], 0, self.lengths[name])


class _Projection:
    def __init__(self, layout, history, model, noise, x, shifts, feather, strength):
        layout.check(x)
        layout.check(noise)
        self.layout, self.shifts, self.strength = layout, shifts, strength
        self.sampling = model.model_sampling
        if not isinstance(self.sampling, CONST):
            raise ValueError("[Cgzg H3 Supervision] requires H3 CONST/flow sampling, not EPS or v-prediction")
        # Normalize history with the exact active H3 model, including any native
        # audio carrier scaling. Use current full geometry (not previous geometry).
        raw = torch.zeros_like(x)
        for name, tail in history.items():
            layout.head(raw, name).copy_(tail.to(device=x.device, dtype=x.dtype))
        normalized = model.process_latent_in(raw)
        layout.check(normalized)
        self.history = {name: layout.head(normalized, name).clone() for name in history}
        del raw, normalized
        # Reuse the actual KSAMPLER noise: fixed throughout the whole run.
        self.noise = {name: layout.head(noise, name).to(device=x.device, dtype=x.dtype).clone() for name in history}
        self.weights = {}
        for name, head in self.history.items():
            if name == "audio" and feather:
                n = min(feather, layout.lengths[name])
                w = torch.ones(layout.lengths[name], device=x.device, dtype=x.dtype)
                ramp = torch.arange(1, n + 1, device=x.device, dtype=torch.float32)
                w[-n:] = (0.5 + 0.5 * torch.cos(ramp * math.pi / n)).to(x.dtype)
                w[-1] = 0
                self.weights[name] = w.reshape(1, 1, 1, -1)
            else:
                self.weights[name] = None

    def clock(self, sigma, name):
        if name == "audio" and self.shifts is not None:
            v, a = self.shifts
            # T8 dual-clock Euler carries the audio stream on its own clock.
            return a * sigma / (v + (a - v) * sigma)
        # Native Euler's AV carrier already uses the video clock.
        return sigma

    def apply(self, x, sigma, final=False):
        self.layout.check(x)
        for name, clean in self.history.items():
            dest = self.layout.head(x, name)
            s = torch.as_tensor(sigma, device=dest.device, dtype=dest.dtype)
            if s.numel() not in (1, dest.shape[0]):
                raise ValueError("[Cgzg H3 Supervision] invalid sigma batch")
            s = self.clock(s, name)
            # At the endpoint use the normalized clean history exactly.
            target = clean if final else self.sampling.noise_scaling(s, self.noise[name], clean)
            weight = self.weights[name]
            strength = 1.0 if final else self.strength
            if strength == 0:
                continue
            if weight is None and strength == 1.0:
                dest.copy_(target)
            elif weight is None:
                dest.lerp_(target, strength)
            else:
                w = weight * strength
                # Exact hard part; no rounding from lerp at its endpoints.
                mixed = torch.lerp(dest, target, w)
                dest.copy_(torch.where(w == 1, target, torch.where(w == 0, dest, mixed)))
        return x


class _ModelProxy:
    """Delegate original KSamplerX0Inpaint attributes and calls unchanged."""
    def __init__(self, model, projection, switch_at=None, upstream_mask=None):
        self._model, self._projection = model, projection
        self.calls = 0
        self._switch_at = switch_at
        self._upstream_mask = upstream_mask
        self.hard = None

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, x, sigma, *args, **kwargs):
        # In-place so Euler's derivative and update see the SAME projected x
        # as the model. Calling the original model with a separate copy would
        # leave the integrator using a stale state.
        if self._switch_at is not None and self.calls >= self._switch_at:
            if self.hard is None:
                self.hard = NativeHardPhase(self._model, self._projection, x, self._upstream_mask)
                print(f"[Cgzg H3 Hybrid] native hard lock starts at evaluation {self.calls+1}")
            result = self.hard.call(x, sigma, *args, **kwargs)
        else:
            self._projection.apply(x, sigma)
            result = self._model(x, sigma, *args, **kwargs)
        self.calls += 1
        return result


def _dual_shifts(function, extra_args, layout):
    name = getattr(function, "__name__", "")
    if name == "sample_euler":
        return None
    if name != "sample_minimax_h3_dual_clock_euler":
        raise ValueError(f"[Cgzg H3 Supervision] unsupported sampler {name!r}; use T8 dual_clock_euler or standard euler")
    if set(layout.shapes) != {"video", "audio"}:
        raise ValueError("[Cgzg H3 Supervision] T8 requires native joint AV")
    options = (extra_args or {}).get("model_options", {}).get("transformer_options", {})
    values = []
    for stream in ("video", "audio"):
        shift = getattr(function, f"_minimax_h3_shift_{stream}", None)
        if shift is None:
            shift = options.get(f"minimax_h3_sigma_shift_{stream}")
        if shift is None or not math.isfinite(float(shift)) or float(shift) <= 0:
            raise ValueError(f"[Cgzg H3 Supervision] missing/invalid T8 {stream} shift metadata; update T8 or recreate sampler")
        values.append(float(shift))
    for attr, actual in (("_minimax_h3_video_values", layout.slices["video"][1]), ("_minimax_h3_packed_values", layout.total)):
        expected = getattr(function, attr, actual)
        if int(expected) != actual:
            raise ValueError("[Cgzg H3 Supervision] T8 sampler geometry mismatch; connect current_latent to both T8 and supervision")
    return tuple(values)


def _validate_schedule(sigmas):
    s = sigmas.detach().to(device="cpu", dtype=torch.float64)
    if (s.ndim != 1 or s.numel() < 2 or not torch.isfinite(s).all()
            or (s < 0).any() or (s > 1.000001).any()
            or not (s[:-1] > s[1:]).all() or float(s[-1]) != 0.0):
        raise ValueError("[Cgzg H3 Supervision] requires strictly descending flow sigmas in [0,1], ending at 0; partial starts are supported, unfinished schedules are not")


def _wrap_sampler(sampler, layout, history, feather, strength, continuation_mode='full_supervision', supervision_steps=2):
    original = getattr(sampler, "sampler_function", None)
    if not isinstance(sampler, comfy.samplers.KSAMPLER) or not callable(original):
        raise TypeError("[Cgzg H3 Supervision] expected a Comfy KSAMPLER")
    if getattr(original, "_cgzg_h3_supervision", False):
        raise ValueError("[Cgzg H3 Supervision] do not wrap an already supervised sampler")
    if getattr(original, "__name__", "") not in ("sample_euler", "sample_minimax_h3_dual_clock_euler"):
        raise ValueError("[Cgzg H3 Supervision] only T8 dual_clock_euler and stock euler are supported in this alpha")

    @functools.wraps(original)
    @torch.no_grad()
    def supervised(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        _validate_schedule(sigmas)
        layout.check(x)
        args = {} if extra_args is None else extra_args
        # Keep upstream masks intact, but reject overlapping nontrivial masks:
        # their native inpaint operation would undo the external projection.
        mask = args.get("denoise_mask")
        if mask is not None:
            layout.check(mask)
            for name in history:
                if not bool((layout.head(mask, name) == 1).all()):
                    raise ValueError(f"[Cgzg H3 Supervision] upstream {name} mask overlaps history; bypass old Continued / Masked nodes")
        guider = getattr(model, "inner_model", None)
        base = getattr(guider, "inner_model", None)
        noise = getattr(model, "noise", None)
        if base is None or not callable(getattr(base, "process_latent_in", None)) or not isinstance(noise, torch.Tensor):
            raise RuntimeError("[Cgzg H3 Supervision] incompatible Comfy KSAMPLER model wrapper: missing base model or noise")
        shifts = _dual_shifts(original, args, layout)
        if shifts is not None:
            audio_scale = getattr(base.model_sampling, "audio_scale", 1.0)
            if not math.isclose(float(audio_scale), 1.0, rel_tol=1e-6):
                raise ValueError("[Cgzg H3 Supervision] T8 dual-clock requires its patched MODEL output connected to BasicGuider (audio_scale must be 1)")
        projection = _Projection(layout, history, base, noise, x, shifts, feather, strength)
        switch = hard_start(continuation_mode, supervision_steps, len(sigmas)-1)
        proxy = _ModelProxy(model, projection, switch, mask)
        print(f"[Cgzg H3 Unified] mode={continuation_mode}, supervision={switch}, hard={len(sigmas)-1-switch}")
        print(f"[Cgzg H3 Supervision] start: sampler={original.__name__}, shifts={shifts}, steps={len(sigmas)-1}, refresh={strength}, audio_feather={feather}")

        def on_step(info):
            # Comfy's denoised_output is sourced from callback x0. Correct a
            # separate copy on the last step, never the live Euler derivative.
            if callback is None:
                return
            if int(info["i"]) == len(sigmas) - 2:
                info = dict(info)
                denoised = info["denoised"].clone()
                if proxy.hard is not None:
                    proxy.hard.restore(denoised)
                else:
                    projection.apply(denoised, 0.0, final=True)
                info["denoised"] = denoised
            callback(info)

        result = original(proxy, x, sigmas, extra_args=args, callback=on_step if callback is not None else None, disable=disable, **kwargs)
        if proxy.calls != len(sigmas) - 1:
            raise RuntimeError(f"[Cgzg H3 Supervision] unexpected number of Euler evaluations: {proxy.calls} vs {len(sigmas)-1}")
        if proxy.hard is not None:
            proxy.hard.restore(result)
        else:
            projection.apply(result, 0.0, final=True)
        print(f"[Cgzg H3 Supervision] completed {proxy.calls} evaluations; history restored at sigma=0")
        return result

    supervised._cgzg_h3_supervision = True
    # Copy, never modify the upstream sampler (it may be shared by other paths).
    wrapped = copy.copy(sampler)
    wrapped.sampler_function = supervised
    wrapped.extra_options = dict(getattr(sampler, "extra_options", {}))
    wrapped.inpaint_options = dict(getattr(sampler, "inpaint_options", {}))
    return wrapped


class H3SamplingSupervision:
    CATEGORY = "Cgzg/H3"
    RETURN_TYPES = ("LATENT", "SAMPLER", "INT")
    RETURN_NAMES = ("latent", "sampler", "trim_frames")
    FUNCTION = "supervise"
    DESCRIPTION = "Unified H3 continuation: native full_hard, original full_supervision, or custom early supervised steps then native hard mask. Custom/supervised support stock Euler and T8 dual-clock Euler only; end sigma must be 0. No extra model calls."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "current_latent": ("LATENT",),
            "continued_latent": ("LATENT",),
            "sampler": ("SAMPLER",),
            "overlap_frames": ("INT", {"default": 39, "min": 39, "max": 9999, "step": 51}),
            "audio_feather_ticks": ("INT", {"default": 8, "min": 0, "max": 256, "tooltip": "0 = exact audio overlap; >0 = release the last audio ticks with a cosine blend."}),
            "refresh_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Fixed strength for supervised evaluations only. Default 1 reproduces the old supervisor; ignored in full_hard."}),
            "continuation_mode": (list(MODES), {"default": "full_supervision", "tooltip": "full_hard = original native hard continuation; full_supervision = old per-step sigma projection; custom = supervised steps then native hard lock."}),
            "supervision_steps": ("INT", {"default": 2, "min": 0, "max": 10000, "step": 1, "tooltip": "custom only: number of initial supervised model evaluations, then native hard lock. 0 = full hard."}),
        }}

    @torch.no_grad()
    def supervise(self, current_latent, continued_latent, sampler, overlap_frames=39, audio_feather_ticks=8, refresh_strength=1.0, continuation_mode='full_supervision', supervision_steps=2):
        hard_start(continuation_mode, supervision_steps, 1)
        # Reuse the original direct hard-mask implementation exactly, including
        # its audio feather and input/output mask contract. No wrapper needed.
        if continuation_mode == "full_hard" or (continuation_mode == "custom" and supervision_steps == 0):
            latent, trim = H3LatentContinued().continued(
                current_latent, continued_latent, overlap_frames,
                mode="direct", audio_feather_ticks=audio_feather_ticks)
            return (latent, sampler, trim)
        vsteps, asteps = overlap_steps(int(overlap_frames))
        current, previous = unpack(current_latent["samples"]), unpack(continued_latent["samples"])
        validate_clip(current)
        validate_clip(previous)
        # First release explicitly supports the packed native joint AV path.
        if list(current) != ["video", "audio"] or list(previous) != ["video", "audio"]:
            raise ValueError("[Cgzg H3 Supervision] this alpha requires native joint H3 AV latents (video + audio)")
        if not 0 <= float(refresh_strength) <= 1 or not 0 <= int(audio_feather_ticks) <= 256:
            raise ValueError("[Cgzg H3 Supervision] invalid refresh strength or feather")
        lengths = {"video": vsteps, "audio": asteps}
        masks = unpack_masks(current_latent.get("noise_mask"), current)
        history = {}
        for name, tensor in current.items():
            axis, steps = AXIS[name], lengths[name]
            compatible(tensor, previous[name], axis, steps, name)
            existing = masks.get(name)
            if existing is not None:
                if existing.ndim != tensor.ndim or any(a not in (1, b) for a, b in zip(existing.shape, tensor.shape)):
                    raise ValueError("[Cgzg H3 Supervision] unsupported upstream noise_mask shape")
                if not bool((time_slice(existing.expand(tensor.shape), axis, 0, steps) == 1).all()):
                    raise ValueError(f"[Cgzg H3 Supervision] {name} history already masked; use the original current latent without old continuation")
            # Keep only the needed tail, on CPU until actual sampling.
            history[name] = time_slice(previous[name], axis, -steps).detach().to(device="cpu", copy=True).contiguous()
        layout = _PackedLayout(current, lengths)
        wrapped = _wrap_sampler(sampler, layout, history, int(audio_feather_ticks), float(refresh_strength),
                                continuation_mode, supervision_steps)
        print(f"[Cgzg H3 Supervision] prepared: overlap={overlap_frames}, video={vsteps}, audio={asteps}; current latent and original conditioning unchanged")
        return (current_latent.copy(), wrapped, int(overlap_frames))

# Cgzg unified H3 continuation v1
