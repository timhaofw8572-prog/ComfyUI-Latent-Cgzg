"""Experimental H3 overlap video re-encoding; no audio VAE processing."""
import torch
from comfy.utils import common_upscale
from .h3_timing import frames_from_video_steps


def get_pixels(current, previous, previous_video, video_vae, overlap_frames):
    if video_vae is None:
        raise ValueError("H3 VAE repair modes require video_vae")
    if current.shape[0] != 1 or previous.shape[0] != 1:
        raise ValueError("H3 VAE repair currently supports batch size 1")
    expected_frames = frames_from_video_steps(previous.shape[2])
    if previous_video is None:
        # Decode the full original context; a tail-only decode resets causal history.
        pixels = video_vae.decode(previous)
    else:
        pixels = previous_video
    if not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or pixels.shape[-1] < 3:
        raise ValueError("H3 previous_video/decode must be IMAGE [frames,H,W,3]")
    if pixels.shape[0] not in (expected_frames, overlap_frames):
        raise ValueError(f"H3 previous_video must contain the full {expected_frames} frames or exact {overlap_frames}-frame tail at 24fps; got {pixels.shape[0]}")
    if previous_video is None and pixels.shape[0] != expected_frames:
        raise ValueError("H3 VAE decoded unexpected full-clip frame count")
    pixels = pixels[-overlap_frames:, ..., :3].contiguous()
    width, height = current.shape[-1] * 16, current.shape[-2] * 16
    if tuple(pixels.shape[1:3]) != (height, width):
        pixels = common_upscale(pixels.movedim(-1, 1), width, height, "bilinear", "disabled").movedim(1, -1)
    return pixels


def encode_pixels(video_vae, pixels, current, steps):
    z = video_vae.encode(pixels)
    expected = (current.shape[0], current.shape[1], steps, *current.shape[3:])
    if not isinstance(z, torch.Tensor) or tuple(z.shape) != expected:
        raise ValueError(f"H3 VAE encoded {getattr(z, 'shape', None)}, expected {expected}; use matching H3 VAE")
    return z.to(device=current.device, dtype=current.dtype)


def build_context(current, previous, overlap_frames, steps, previous_video=None, video_vae=None):
    pixels = get_pixels(current, previous, previous_video, video_vae, overlap_frames)
    return encode_pixels(video_vae, pixels, current, steps)
