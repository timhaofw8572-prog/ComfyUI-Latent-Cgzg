"""Experimental first-cell repair. Remaining H3 video cells are copied unchanged."""
from .h3_latent_continued_context_reencode import get_pixels, encode_pixels


def build_context(current, previous, overlap_frames, steps, previous_video=None, video_vae=None):
    pixels = get_pixels(current, previous, previous_video, video_vae, overlap_frames)
    first = encode_pixels(video_vae, pixels[:1], current, 1)
    context = previous[:, :, -steps:, ...].to(device=current.device, dtype=current.dtype).clone()
    context[:, :, :1, ...].copy_(first)
    return context
