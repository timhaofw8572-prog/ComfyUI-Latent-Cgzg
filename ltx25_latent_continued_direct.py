"""Mode A: copy the clean video tail without VAE calls."""


def build_context(current, previous, overlap_frames, context_length,
                  previous_video=None, video_vae=None):
    return previous[:, :, -context_length:, ...]
