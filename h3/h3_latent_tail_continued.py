"""H3 suffix hard continuation, paired with the existing prefix continuation."""
import torch
from .h3_timing import overlap_steps, validate_clip
from .h3_latent_utils import AXIS, unpack, pack, unpack_masks, normal_mask, time_slice, compatible


class H3LatentTailContinued:
    CATEGORY = "Cgzg/H3"
    RETURN_TYPES = ("LATENT", "INT")
    RETURN_NAMES = ("latent", "trim_tail_frames")
    FUNCTION = "continued"
    DESCRIPTION = (
        "Copy a reference H3 head or tail into the current clip's suffix. "
        "Hard-lock the suffix; preserve existing masks outside it. "
        "Use next segment's head for backward continuation. No conditioning or sampler changes."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "current_latent": ("LATENT",),
            "continued_latent": ("LATENT",),
            "overlap_frames": ("INT", {"default": 39, "min": 39, "max": 9999, "step": 51}),
            "source_region": (["head", "tail"], {"default": "head",
                "tooltip": "head: next clip's beginning; tail: reference clip's ending."}),
            "audio_feather_ticks": ("INT", {"default": 0, "min": 0, "max": 256,
                "tooltip": "0 = fully hard audio; 8 = 0.2s release at the BEGINNING of the suffix."}),
        }}

    @torch.no_grad()
    def continued(self, current_latent, continued_latent, overlap_frames=39,
                  source_region="head", audio_feather_ticks=0):
        if source_region not in ("head", "tail"):
            raise ValueError("H3 tail continuation: source_region must be head or tail")
        feather = int(audio_feather_ticks)
        if not 0 <= feather <= 256:
            raise ValueError("H3 tail continuation: invalid audio_feather_ticks")
        vsteps, asteps = overlap_steps(int(overlap_frames))
        current = unpack(current_latent["samples"])
        reference = unpack(continued_latent["samples"])
        validate_clip(current)
        validate_clip(reference)
        if current.keys() != reference.keys():
            raise ValueError("H3 tail continuation: current/reference stream types must match")
        masks = unpack_masks(current_latent.get("noise_mask"), current)
        result, result_masks = {}, {}
        for name, tensor in current.items():
            axis = AXIS[name]
            steps = vsteps if name == "video" else asteps
            compatible(tensor, reference[name], axis, steps, name)
            # A valid H3 full-clip grid and shared overlap make the video suffix
            # start at a five-cell cycle boundary. Do not rotate temporal cells.
            mask = normal_mask(tensor, masks.get(name))
            target = time_slice(mask, axis, -steps)
            dest = tensor.clone()
            dest_tail = time_slice(dest, axis, -steps)
            source = (time_slice(reference[name], axis, 0, steps)
                      if source_region == "head"
                      else time_slice(reference[name], axis, -steps))
            source = source.to(device=dest.device, dtype=dest.dtype)
            # Never silently overwrite a different already-protected prefix
            # if the requested front and rear regions overlap.
            if bool(((target == 0) & (dest_tail != source)).any()):
                raise ValueError(
                    f"H3 tail continuation: conflicting existing hard mask in {name} suffix. "
                    "Use a longer current clip, a shorter overlap, or an unmasked target."
                )
            dest_tail.copy_(source)
            if name == "audio" and feather:
                n = min(feather, steps)
                # Mirror the prefix's release: free at the new->history
                # boundary, taper toward the hard inherited audio.
                ramp = (1.0 - torch.cos(
                    torch.arange(1, n + 1, device=tensor.device, dtype=torch.float32)
                    * (torch.pi / n))) * 0.5
                ramp = ramp.flip(0)
                shape = [1] * tensor.ndim
                shape[axis] = n
                start = time_slice(target, axis, 0, n)
                start.copy_(torch.minimum(start, ramp.reshape(shape)))
                time_slice(target, axis, n, None).zero_()
            else:
                target.zero_()
            result[name], result_masks[name] = dest, mask
        out = current_latent.copy()
        out["samples"] = pack(result)
        out["noise_mask"] = pack(result_masks)
        print(f"[Cgzg H3 Tail] source={source_region}; overlap={overlap_frames} frames, "
              f"video={vsteps}, audio={asteps}, feather={feather}; conditioning unchanged")
        return (out, int(overlap_frames))
