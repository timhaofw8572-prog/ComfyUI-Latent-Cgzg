"""LTX25 tensor structure, mask preservation and exact prefix replacement."""
import torch
from comfy.nested_tensor import NestedTensor
from comfy.utils import reshape_mask


class LTX25LatentUtils:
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
