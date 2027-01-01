"""Private, per-run H3 hard phase. Reuses native H3 mask conditioning and inpaint."""
from contextlib import contextmanager
import operator

MODES = ("full_hard", "full_supervision", "custom")

def hard_start(mode, supervision_steps, total):
    if mode not in MODES:
        raise ValueError(f"Unknown continuation_mode: {mode}")
    n, total = operator.index(supervision_steps), operator.index(total)
    if n < 0 or total < 1:
        raise ValueError("Invalid supervision_steps or runtime step count")
    return 0 if mode == "full_hard" else total if mode == "full_supervision" else min(n, total)

def with_mask_conds(conds, mask_conds):
    """Copy only containers, not tensor payloads or external reference conditions."""
    if not isinstance(conds, dict) or not conds:
        raise RuntimeError("[Cgzg H3 Hybrid] CFGGuider runtime conds unavailable")
    result = {}
    for key, entries in conds.items():
        if entries is None:
            result[key] = None
            continue
        if not isinstance(entries, (list, tuple)):
            raise RuntimeError("[Cgzg H3 Hybrid] unsupported CFGGuider cond container")
        new = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("model_conds"), dict):
                raise RuntimeError("[Cgzg H3 Hybrid] missing runtime model_conds")
            item = entry.copy()
            mc = entry["model_conds"].copy()
            mc.pop("denoise_mask", None)
            mc.pop("audio_denoise_mask", None)
            mc.update(mask_conds)
            item["model_conds"] = mc
            new.append(item)
        result[key] = new
    if not any(result.values()):
        raise RuntimeError("[Cgzg H3 Hybrid] no active conditioning")
    return result

@contextmanager
def native_state(model, anchor, mask_conds):
    """Temporarily update the private sampler and runtime guider, always restore."""
    g = model.inner_model
    old_latent, old_conds = model.latent_image, g.conds
    new_conds = with_mask_conds(old_conds, mask_conds)
    try:
        model.latent_image = anchor
        g.conds = new_conds
        yield
    finally:
        g.conds = old_conds
        model.latent_image = old_latent

class NativeHardPhase:
    def __init__(self, model, projection, x, upstream_mask):
        import torch
        self.layout = projection.layout
        self.projection = projection
        self.model = model
        self.torch = torch
        g = getattr(model, "inner_model", None)
        base = getattr(g, "inner_model", None)
        if base is None or not hasattr(g, "conds") or not hasattr(model, "latent_image"):
            raise RuntimeError("[Cgzg H3 Hybrid] incompatible native guider/inpaint interface")
        if not callable(getattr(base, "scale_latent_inpaint", None)):
            raise RuntimeError("[Cgzg H3 Hybrid] native scale_latent_inpaint missing")
        self.layout.check(model.latent_image)
        # The original live sampler latent_image is already in model coordinates.
        self.anchor = model.latent_image.clone()
        self.mask = (torch.ones_like(x, dtype=torch.float32) if upstream_mask is None
                     else upstream_mask.to(device=x.device, dtype=torch.float32).clone())
        self.layout.check(self.mask)
        for name, clean in projection.history.items():
            self.layout.head(self.anchor, name).copy_(clean)
            dst = self.layout.head(self.mask, name)
            w = projection.weights[name]
            if w is None:
                dst.zero_()
            else:
                dst.copy_(torch.minimum(dst, 1.0 - w.to(dtype=dst.dtype)))
        shapes = getattr(base, "latent_shapes", None)
        expected = list(self.layout.shapes.values())
        if shapes is None or [tuple(s) for s in shapes] != expected:
            raise RuntimeError("[Cgzg H3 Hybrid] native latent_shapes mismatch; cannot safely switch hard conditioning")
        # API was renamed in ComfyUI core; support both names, fail closed.
        self.mask_conds = None
        for name in ("denoise_mask_conds", "_denoise_mask_conds"):
            fn = getattr(base, name, None)
            if callable(fn):
                masks = fn(self.mask, shapes)
                if isinstance(masks, dict) and "denoise_mask" in masks:
                    self.mask_conds = masks
                    break
        if self.mask_conds is None:
            raise RuntimeError("[Cgzg H3 Hybrid] core did not create native video mask conditioning")
        if bool((self.layout.head(self.mask, "audio") < 1).any()) and "audio_denoise_mask" not in self.mask_conds:
            raise RuntimeError("[Cgzg H3 Hybrid] core did not create native audio mask conditioning")
        # Reject dynamic guider mask callbacks: they could silently override the
        # new local mask without rebuilding the model-side conditions.
        with_mask_conds(g.conds, self.mask_conds)

    def check_options(self, kwargs):
        options = kwargs.get("model_options") or {}
        if options.get("denoise_mask_function") is not None:
            raise RuntimeError("[Cgzg H3 Hybrid] another dynamic mask function is active")

    def restore(self, x):
        # Restore only exact locked cells. Fractional audio already passed
        # through native inpaint; don't feather-blend a second time.
        self.layout.check(x)
        for name, clean in self.projection.history.items():
            dest = self.layout.head(x, name)
            mask = self.layout.head(self.mask, name)
            dest.copy_(self.torch.where(mask == 0, clean, dest))
        return x

    def call(self, x, sigma, *args, **kwargs):
        if args:
            raise RuntimeError("[Cgzg H3 Hybrid] unsupported positional sampler arguments")
        self.check_options(kwargs)
        self.restore(x)  # switch the live Euler state, not just its model input
        call_args = dict(kwargs)
        call_args["denoise_mask"] = self.mask
        with native_state(self.model, self.anchor, self.mask_conds):
            result = self.model(x, sigma, **call_args)
        return self.restore(result)
