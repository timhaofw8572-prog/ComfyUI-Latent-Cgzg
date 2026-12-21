"""LTX25 video/audio temporal grids; preserves the v0.5 rounding rules."""


class LTX25Timing:
    VIDEO_FACTOR = 8
    AUDIO_RATE = 25.0

    @classmethod
    def video_context_length(cls, overlap_frames):
        if overlap_frames < 1 or (overlap_frames - 1) % cls.VIDEO_FACTOR:
            raise ValueError("交接帧数必须为1、9、17、25……（8k+1）")
        return (overlap_frames - 1) // cls.VIDEO_FACTOR + 1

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
