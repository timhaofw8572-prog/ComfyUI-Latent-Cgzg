"""Validate H3 native streams and manipulate per-stream noise masks."""
import torch
from comfy.nested_tensor import NestedTensor

AXIS = {"video": 2, "audio": 3}


def unpack(samples):
    if isinstance(samples, NestedTensor):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    elif isinstance(samples, torch.Tensor):
        parts = [samples]
    else:
        raise TypeError("Unsupported H3 latent samples")
    if len(parts) not in (1, 2):
        raise ValueError("Expected one H3 stream or a video/audio pair")
    streams = {}
    for t in parts:
        if not isinstance(t, torch.Tensor) or not t.is_floating_point() or any(d < 1 for d in t.shape):
            raise ValueError("H3 streams must be nonempty floating-point tensors")
        if t.ndim == 5 and t.shape[1] == 24:
            name = "video"
        elif t.ndim == 4 and t.shape[1:3] == (32, 2):
            name = "audio"
        else:
            raise ValueError(f"Not a native H3 stream: {tuple(t.shape)} (expected B,24,T,H,W or B,32,2,T)")
        if name in streams:
            raise ValueError("Duplicate H3 stream")
        streams[name] = t
    if len(parts) == 2 and list(streams) != ["video", "audio"]:
        raise ValueError("H3 AV order must be video then audio")
    if len(parts) == 2 and parts[0].shape[0] != parts[1].shape[0]:
        raise ValueError("H3 AV batch mismatch")
    return streams


def pack(streams):
    if len(streams) == 2:
        return NestedTensor((streams["video"], streams["audio"]))
    return next(iter(streams.values()))


def unpack_masks(mask, streams):
    if mask is None:
        return {}
    if isinstance(mask, NestedTensor):
        parts = list(mask.unbind())
    elif isinstance(mask, (list, tuple)):
        parts = list(mask)
    elif isinstance(mask, torch.Tensor) and len(streams) == 1:
        parts = [mask]
    else:
        raise ValueError("H3 joint AV requires a nested video/audio noise_mask; do not use a stock single-stream mask")
    if len(parts) != len(streams):
        raise ValueError("H3 noise_mask stream count mismatch")
    return dict(zip(streams, parts))


def normal_mask(tensor, mask=None):
    # Match native tensor rank; permit broadcast dimensions but never resize time.
    if mask is None:
        return torch.ones(tensor.shape, device=tensor.device, dtype=torch.float32)
    if not isinstance(mask, torch.Tensor):
        raise TypeError("H3 noise_mask stream must be a tensor")
    m = mask.to(device=tensor.device, dtype=torch.float32)
    if m.ndim != tensor.ndim or any(a not in (1, b) for a, b in zip(m.shape, tensor.shape)):
        raise ValueError(f"H3 noise_mask cannot broadcast: {tuple(m.shape)} -> {tuple(tensor.shape)}")
    if not torch.isfinite(m).all() or (m < 0).any() or (m > 1).any():
        raise ValueError("H3 noise_mask must be finite and in [0,1]")
    return m.expand(tensor.shape).clone()


def time_slice(tensor, axis, start, stop=None):
    idx = [slice(None)] * tensor.ndim
    idx[axis] = slice(start, stop)
    return tensor[tuple(idx)]


def compatible(current, previous, axis, steps, name):
    if current.ndim != previous.ndim or any(a != b for i, (a, b) in enumerate(zip(current.shape, previous.shape)) if i != axis):
        raise ValueError(f"H3 {name} geometry mismatch: {tuple(current.shape)} vs {tuple(previous.shape)}")
    if previous.shape[axis] < steps or current.shape[axis] <= steps:
        raise ValueError(f"H3 {name}: overlap {steps} cells must fit source and leave a nonempty new region")


def replace_prefix(current, context, axis, steps):
    dst = current.clone()
    head = time_slice(dst, axis, 0, steps)
    if context.shape != head.shape:
        raise ValueError(f"H3 context shape mismatch: {tuple(context.shape)} vs {tuple(head.shape)}")
    head.copy_(context.to(device=dst.device, dtype=dst.dtype))
    return dst
