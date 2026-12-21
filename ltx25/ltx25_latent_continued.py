"""Cgzg LTX2.5 Continued v0.5 — hard-mask AV continuation dispatcher."""
import math
import torch
from comfy.nested_tensor import NestedTensor
from .ltx25_latent_utils import LTX25LatentUtils
from .ltx25_timing import LTX25Timing
from . import ltx25_latent_continued_direct as direct
from . import ltx25_latent_continued_first_frame_repair as repair
from . import ltx25_latent_continued_context_reencode as reencode


class LTX25LatentContinued(LTX25LatentUtils, LTX25Timing):
    MODES = {
        "direct": direct.build_context,
        "first_frame_repair": repair.build_context,
        "context_reencode": reencode.build_context,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "current_latent": ("LATENT",),
                "continued_latent": ("LATENT",),
                "overlap_frames": ("INT", {"default": 9, "min": 1,
                                              "max": 100001, "step": 8}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0,
                                    "max": 120.0, "step": 0.01}),
                "mode": (list(cls.MODES), {"default": "direct"}),
            },
            "optional": {
                "previous_video": ("IMAGE",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "continued"
    CATEGORY = "Cgzg/LTX2.5"

    @torch.no_grad()
    def continued(self, current_latent, continued_latent, overlap_frames, fps,
                  mode, previous_video=None, video_vae=None, audio_vae=None):
        video_length = self.video_context_length(overlap_frames)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS必须为有限正数")
        if mode not in self.MODES:
            raise ValueError(f"未知续接模式：{mode}")
        current = self.identify_latent(current_latent)
        previous = self.identify_latent(continued_latent)
        masks = self.identify_masks(current_latent, current)
        common = current.keys() & previous.keys()
        if not common:
            raise ValueError("两段Latent没有共同模态")
        lengths = {}
        if "video" in common:
            lengths["video"] = video_length
        if "audio" in common:
            lengths["audio"] = self.audio_context_length(current, previous, overlap_frames, fps, audio_vae)
        for key, length in lengths.items():
            self.check_context(current[key], previous[key], length, key)
        if "video" in common and mode != "direct" and video_vae is None:
            raise ValueError(f"{mode} 模式需要连接video_vae")
        print(f"[Cgzg Continued v0.5] mode={mode}, overlap={overlap_frames}, fps={fps}")
        print(f"[Cgzg] current={list(current)}, previous={list(previous)}")
        result_samples, result_masks = {}, {}
        for key, samples in current.items():
            if key not in common:
                result_samples[key] = samples
                # 未参与续接的已有遮罩原样保留；无则填1以构建联合遮罩。
                existing = masks.get(key)
                result_masks[key] = existing if existing is not None else self.make_mask(samples, 0)
                print(f"[Cgzg] {key} 不参与续接，保持原始数据")
                continue
            length = lengths[key]
            if key == "video":
                context = self.MODES[mode](samples, previous[key], overlap_frames,
                                           length, previous_video, video_vae)
            else:
                context = previous[key][:, :, -length:, ...]
            result_samples[key] = self.replace_head(samples, context, length)
            result_masks[key] = self.make_mask(samples, length, masks.get(key))
            print(f"[Cgzg] {key}: 硬保护={length}, 未来={samples.shape[2]-length}, 总长={samples.shape[2]}, 复制验证通过")
        result = current_latent.copy()
        if len(result_samples) == 2:
            result["samples"] = NestedTensor((result_samples["video"], result_samples["audio"]))
            result["noise_mask"] = NestedTensor((result_masks["video"], result_masks["audio"]))
        else:
            key = next(iter(result_samples))
            result["samples"] = result_samples[key]
            result["noise_mask"] = result_masks[key]
        return (result,)
