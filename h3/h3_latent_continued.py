"""H3 hard AV continuation. No MODEL or CONDITIONING modifications."""
import math
import torch
from .h3_timing import overlap_steps, validate_clip
from .h3_latent_utils import AXIS, unpack, pack, unpack_masks, normal_mask, time_slice, compatible, replace_prefix
from . import h3_latent_continued_direct as direct
from . import h3_latent_continued_first_frame_repair as repair
from . import h3_latent_continued_context_reencode as reencode


class H3LatentContinued:
    MODES = {"direct": direct.build_context, "first_frame_repair": repair.build_context, "context_reencode": reencode.build_context}
    CATEGORY = "Cgzg/H3"
    RETURN_TYPES = ("LATENT", "INT")
    RETURN_NAMES = ("latent", "trim_frames")
    FUNCTION = "continued"
    DESCRIPTION = "Copy the previous H3 tail into the current prefix and hard-mask video. Native 24fps; full-clip conditioning remains unchanged. VAE repair modes are experimental."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "current_latent": ("LATENT",),
            "continued_latent": ("LATENT",),
            "overlap_frames": ("INT", {"default": 39, "min": 39, "max": 9999, "step": 51}),
            "mode": (list(cls.MODES), {"default": "direct"}),
            "audio_feather_ticks": ("INT", {"default": 8, "min": 0, "max": 256, "tooltip": "0 = fully hard audio; 8 = 0.2 seconds of fractional release at the end of the audio overlap."}),
        }, "optional": {"previous_video": ("IMAGE",), "video_vae": ("VAE",)}}

    @torch.no_grad()
    def continued(self, current_latent, continued_latent, overlap_frames, mode="direct", audio_feather_ticks=8, previous_video=None, video_vae=None):
        if mode not in self.MODES:
            raise ValueError(f"Unknown H3 continuation mode: {mode}")
        vsteps, asteps = overlap_steps(int(overlap_frames))
        current = unpack(current_latent["samples"])
        previous = unpack(continued_latent["samples"])
        validate_clip(current)
        validate_clip(previous)
        # Explicitly require a matching stream set: avoid silently regenerating audio.
        if current.keys() != previous.keys():
            raise ValueError("H3 current and previous must contain the same stream types (AV, video-only or audio-only)")
        masks = unpack_masks(current_latent.get("noise_mask"), current)
        result, result_masks = {}, {}
        for name, tensor in current.items():
            axis = AXIS[name]
            steps = vsteps if name == "video" else asteps
            compatible(tensor, previous[name], axis, steps, name)
            old_mask = normal_mask(tensor, masks.get(name))
            if name == "video":
                context = self.MODES[mode](tensor, previous[name], overlap_frames, steps, previous_video, video_vae)
            else:
                context = time_slice(previous[name], axis, -steps)
            result[name] = replace_prefix(tensor, context, axis, steps)
            head = time_slice(old_mask, axis, 0, steps)
            if name == "audio" and audio_feather_ticks > 0:
                n = min(int(audio_feather_ticks), steps)
                # Apply the release only within the inherited overlap; respect stricter upstream masks.
                release = (1.0 - torch.cos(torch.arange(1, n + 1, device=tensor.device, dtype=torch.float32) * (math.pi / n))) * 0.5
                hard = time_slice(head, axis, 0, steps - n)
                hard.zero_()
                tail = time_slice(head, axis, steps - n, steps)
                shape = [1] * tensor.ndim
                shape[axis] = n
                tail.copy_(torch.minimum(tail, release.reshape(shape)))
            else:
                head.zero_()
            result_masks[name] = old_mask
        out = current_latent.copy()
        out["samples"] = pack(result)
        out["noise_mask"] = pack(result_masks)
        print(f"[Cgzg H3] {mode}; overlap={overlap_frames} frames, video={vsteps}, audio={asteps}, audio_feather={audio_feather_ticks}; conditioning unchanged")
        return (out, int(overlap_frames))
