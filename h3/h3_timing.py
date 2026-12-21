"""Native H3 full-run grid: 17k+5 frames, 5k+2 video cells; 24fps/40Hz."""
FPS = 24
AUDIO_HZ = 40


def frames_from_video_steps(steps):
    if steps < 2 or (steps - 2) % 5:
        raise ValueError(f"H3 full clip requires 5k+2 video latent steps, got {steps}")
    return 17 * ((steps - 2) // 5) + 5


def audio_steps_for_frames(frames):
    # Integer nearest rounding; denominators of 3 cannot land on a tie.
    return (frames * 5 + 1) // 3


def overlap_steps(frames):
    if frames < 39 or (frames - 39) % 51:
        raise ValueError("H3 overlap_frames must be 39, 90, 141, 192, ... (39+51k).")
    return 5 * ((frames - 5) // 17) + 2, frames * 5 // 3


def validate_clip(streams):
    if "video" in streams:
        frames = frames_from_video_steps(streams["video"].shape[2])
        if "audio" in streams:
            expected = audio_steps_for_frames(frames)
            if streams["audio"].shape[-1] != expected:
                raise ValueError(f"H3 AV clock mismatch: {frames} frames require {expected} audio cells; got {streams['audio'].shape[-1]}")
        return frames
    return None
