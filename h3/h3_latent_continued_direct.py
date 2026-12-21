"""Direct native H3 video tail, no VAE calls."""
def build_context(current, previous, overlap_frames, steps, previous_video=None, video_vae=None):
    return previous[:, :, -steps:, ...]
