"""Mode B: re-encode the first overlap frame, copy remaining clean latents."""
import torch
from .ltx25_latent_continued_context_reencode import get_context_pixels, encode_pixels


def build_context(current, previous, overlap_frames, context_length,
                  previous_video=None, video_vae=None):
    pixels = get_context_pixels(previous, previous_video, video_vae, overlap_frames)
    first = encode_pixels(pixels[:1], current, video_vae, 1)
    if context_length == 1:
        return first
    tail = previous[:, :, -(context_length - 1):, ...].to(
        device=current.device, dtype=current.dtype)
    return torch.cat((first, tail), dim=2)
