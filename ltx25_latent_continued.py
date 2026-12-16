"""Cgzg LTX2.5 Continued v0.5 — hard-mask AV continuation dispatcher."""
import math
import torch
from comfy.nested_tensor import NestedTensor
from comfy.utils import reshape_mask
from . import ltx25_latent_continued_direct as direct
from . import ltx25_latent_continued_first_frame_repair as repair
from . import ltx25_latent_continued_context_reencode as reencode


class LTX25LatentContinued:
    VIDEO_FACTOR = 8
    AUDIO_RATE = 25.0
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

    @staticmethod
    def identify_latent(latent):
        samples = latent["samples"]
        if isinstance(samples, NestedTensor):
            parts = samples.unbind()
            if len(parts) != 2 or parts[0].ndim != 5 or parts[1].ndim != 4:
                raise ValueError("联合Latent必须按顺序包含五维视频、四维音频")
            streams = {"video": parts[0], "audio": parts[1]}
        elif isinstance(samples, torch.Tensor) and samples.ndim in (4, 5):
            streams = {"video" if samples.ndim == 5 else "audio": samples}
        else:
            raise TypeError("无法识别LTX Latent")
        for name, tensor in streams.items():
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or any(n < 1 for n in tensor.shape):
                raise ValueError(f"{name} Latent必须是非空浮点张量")
        return streams

    @staticmethod
    def identify_masks(latent, streams):
        mask = latent.get("noise_mask")
        if mask is None:
            return {}
        if isinstance(mask, NestedTensor):
            parts = mask.unbind()
            if len(streams) != 2 or len(parts) != 2:
                raise ValueError("联合遮罩结构不匹配")
            return dict(zip(streams, parts))
        if isinstance(mask, torch.Tensor) and len(streams) == 1:
            return {next(iter(streams)): mask}
        raise ValueError("Noise Mask与Latent类型不匹配")

    @staticmethod
    def check_context(current, previous, length, name):
        if current.shape[:2] + current.shape[3:] != previous.shape[:2] + previous.shape[3:]:
            raise ValueError(f"{name} 两段非时间维度必须一致：{current.shape} / {previous.shape}")
        if length < 1 or length > previous.shape[2]:
            raise ValueError(f"{name} 上一段长度不足：需要{length}，实际{previous.shape[2]}")
        if length >= current.shape[2]:
            raise ValueError(f"{name} 本段没有剩余生成区域")
        if current.dtype != previous.dtype:
            print(f"[Cgzg] {name} 历史精度转换：{previous.dtype} -> {current.dtype}")

    @staticmethod
    def make_mask(samples, length, existing=None):
        # 完整空间、单通道遮罩；已有多通道遮罩不强行压缩。
        target = (samples.shape[0], 1, *samples.shape[2:])
        if existing is None:
            mask = torch.ones(target, dtype=torch.float32, device=samples.device)
        else:
            mask = existing.to(device=samples.device, dtype=torch.float32)
            if not torch.isfinite(mask).all():
                raise ValueError("原遮罩包含NaN或Inf")
            compatible = mask.ndim == samples.ndim and all(
                m == 1 or m == s for m, s in zip(mask.shape, samples.shape))
            if compatible:
                channels = mask.shape[1]
                mask = mask.expand(samples.shape[0], channels, *samples.shape[2:]).clone()
            else:
                # 使用ComfyUI的原生遮罩形状适配；避免静默错误时间轴。
                if mask.ndim >= 3 and mask.ndim == samples.ndim and mask.shape[2] not in (1, samples.shape[2]):
                    raise ValueError("原遮罩时间长度不匹配")
                mask = reshape_mask(mask, target).clone()
                if tuple(mask.shape) != target:
                    raise ValueError(f"原遮罩无法适配目标形状：{mask.shape} / {target}")
        if length:
            mask[:, :, :length, ...] = 0.0
        return mask

    @classmethod
    def audio_grid(cls, audio_vae, fps):
        if audio_vae is None:
            print("[Cgzg] 未连接Audio VAE，使用默认25Hz及round换算")
            return lambda frames: round(frames / fps * cls.AUDIO_RATE)
        model = getattr(audio_vae, "first_stage_model", None)
        fn = getattr(model, "num_of_latents_from_frames", None)
        if not callable(fn):
            raise ValueError("连接的audio_vae没有LTX音频时间换算接口")
        return lambda frames: int(fn(frames, fps))

    @classmethod
    def audio_context_length(cls, current, previous, overlap_frames, fps, audio_vae):
        grid = cls.audio_grid(audio_vae, fps)
        length = max(1, grid(overlap_frames))
        for label, streams in (("本段", current), ("历史", previous)):
            if "video" in streams and "audio" in streams:
                frames = (streams["video"].shape[2] - 1) * cls.VIDEO_FACTOR + 1
                actual = streams["audio"].shape[2]
                expected = grid(frames)
                if abs(actual - expected) > 1:
                    raise ValueError(f"{label}音视频时间长度不匹配：音频实际{actual}，预期{expected}；检查FPS、VAE或裁剪")
                if actual != expected:
                    print(f"[Cgzg] {label}音频时间网格差1格：{actual}/{expected}")
                if label == "历史":
                    if frames < overlap_frames:
                        raise ValueError("历史视频时间不足")
                    tail_grid = actual - grid(frames - overlap_frames)
                    if tail_grid != length:
                        print(f"[Cgzg] 音频尾端网格差：{tail_grid} vs {length}；采用本段前缀长度，从历史尾端对齐")
        return length

    @staticmethod
    def replace_head(current, context, length):
        expected = (current.shape[0], current.shape[1], length, *current.shape[3:])
        if tuple(context.shape) != expected:
            raise ValueError(f"历史上下文形状不匹配：{context.shape} / {expected}")
        context = context.to(device=current.device, dtype=current.dtype)
        result = current.clone()
        result[:, :, :length, ...].copy_(context)
        # 检查节点内的替换，不等于采样后历史仍保持不变。
        if not torch.equal(result[:, :, :length, ...], context):
            raise RuntimeError("历史复制验证失败（可能存在NaN）")
        if not torch.equal(result[:, :, length:, ...], current[:, :, length:, ...]):
            raise RuntimeError("未来区域保持验证失败（可能存在NaN）")
        return result

    @torch.no_grad()
    def continued(self, current_latent, continued_latent, overlap_frames, fps,
                  mode, previous_video=None, video_vae=None, audio_vae=None):
        if overlap_frames < 1 or (overlap_frames - 1) % self.VIDEO_FACTOR:
            raise ValueError("交接帧数必须为1、9、17、25……（8k+1）")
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
            lengths["video"] = (overlap_frames - 1) // self.VIDEO_FACTOR + 1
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
