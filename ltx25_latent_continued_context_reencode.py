"""Mode C and shared video VAE helpers for modes B/C."""
import torch
from comfy.utils import common_upscale


def get_context_pixels(previous, previous_video, video_vae, overlap_frames):
    if video_vae is None:
        raise ValueError("VAE修正模式必须连接 video_vae")
    if previous.shape[0] != 1:
        raise ValueError("VAE修正模式暂只支持 batch_size=1")
    expected_frames = (previous.shape[2] - 1) * 8 + 1
    if previous_video is None:
        print("[Cgzg] 内部完整历史VAE解码（显存不足时由ComfyUI处理）")
        pixels = video_vae.decode(previous)
    else:
        print("[Cgzg] 使用外部历史视频")
        pixels = previous_video
    if not isinstance(pixels, torch.Tensor):
        raise TypeError("历史视频必须是IMAGE张量")
    if pixels.ndim == 5 and pixels.shape[0] == 1:
        pixels = pixels[0]
    if pixels.ndim != 4 or pixels.shape[-1] < 3:
        raise ValueError(f"历史视频应为[F,H,W,C]，实际={tuple(pixels.shape)}")
    if pixels.shape[0] != expected_frames:
        raise ValueError(f"历史画面帧数={pixels.shape[0]}，历史Latent对应={expected_frames}；请提供同一段完整视频，不要补帧或裁剪")
    return pixels[-overlap_frames:, :, :, :3]


def encode_pixels(pixels, current, video_vae, expected_length):
    factors = getattr(video_vae, "downscale_index_formula", None)
    if not isinstance(factors, (tuple, list)) or len(factors) != 3 or factors[0] != 8:
        raise ValueError("需要时间压缩倍率为8的LTX视频VAE")
    _, sy, sx = factors
    height, width = int(current.shape[-2] * sy), int(current.shape[-1] * sx)
    if tuple(pixels.shape[1:3]) != (height, width):
        print(f"[Cgzg] 历史画面缩放至 {width}x{height}（请确认与当前采样阶段一致）")
        pixels = common_upscale(pixels.movedim(-1, 1), width, height,
                                "bilinear", "center").movedim(1, -1)
    encoded = video_vae.encode(pixels)
    expected = (current.shape[0], current.shape[1], expected_length,
                current.shape[3], current.shape[4])
    if not isinstance(encoded, torch.Tensor) or tuple(encoded.shape) != expected:
        raise ValueError(f"VAE编码形状不符：实际={getattr(encoded, 'shape', None)}，期望={expected}")
    return encoded.to(device=current.device, dtype=current.dtype)


def build_context(current, previous, overlap_frames, context_length,
                  previous_video=None, video_vae=None):
    pixels = get_context_pixels(previous, previous_video, video_vae, overlap_frames)
    return encode_pixels(pixels, current, video_vae, context_length)
