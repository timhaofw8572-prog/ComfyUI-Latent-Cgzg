"""Numbered, CPU SafeTensors persistence for native H3 streams."""
import json
import os
import re
import tempfile
from pathlib import Path
import folder_paths
from safetensors import safe_open
from safetensors.torch import save_file
from .h3_latent_utils import unpack, pack, normal_mask
from .h3_timing import validate_clip

FORMAT = "cgzg_h3_latent_v1"


def default_directory():
    return os.path.join(folder_paths.get_output_directory(), "h3")


def normalize_path_input(path):
    """Accept bare paths or one matching pair of outer ASCII quotes."""
    path = path.strip()
    if len(path) >= 2 and path[0] in ('"', "'") and path[-1] == path[0]:
        path = path[1:-1]
    return path


def directory(path):
    path = normalize_path_input(path)
    if not path.strip():
        raise ValueError("H3 path must not be empty")
    p = Path(os.path.expandvars(os.path.expanduser(path)))
    if not p.is_absolute():
        p = Path(folder_paths.get_output_directory()) / p
    return p


def valid_prefix(prefix):
    if not prefix or prefix in (".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', prefix) or prefix.endswith((".", " ")):
        raise ValueError("filename_prefix must be a valid nonempty filename prefix, not a path")
    return prefix


def resolve_path(load_path, filename_prefix, index):
    p = directory(load_path)
    if p.is_file():
        if p.suffix.lower() != ".safetensors":
            raise ValueError("H3 load requires a .safetensors file")
        return p
    prefix = valid_prefix(filename_prefix)
    if index < 1:
        raise ValueError("index must be >= 1")
    p = p / f"{prefix}_{index:05d}.safetensors"
    if not p.is_file():
        raise FileNotFoundError(str(p))
    return p


def tensor_cpu(tensor):
    return tensor.detach().to("cpu", copy=True).contiguous()


def save_latent(latent, save_path, filename_prefix):
    streams = unpack(latent["samples"])
    validate_clip(streams)
    # Save the complete sampled clip, not its temporary denoising mask.
    # Do not mutate the incoming LATENT; downstream samplers may still need it.
    tensors = {name: tensor_cpu(t) for name, t in streams.items()}
    extra = {}
    for key, value in latent.items():
        if key in ("samples", "noise_mask"):
            continue
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError, OverflowError):
            print(f"[Cgzg H3] save skipped non-JSON metadata: {key}")
        else:
            extra[key] = value
    meta = {"format": FORMAT, "extra_json": json.dumps(extra, ensure_ascii=False, allow_nan=False)}
    folder = directory(save_path)
    folder.mkdir(parents=True, exist_ok=True)
    prefix = valid_prefix(filename_prefix)
    pat = re.compile(re.escape(prefix) + r"_(\d{5,})\.safetensors$")
    index = max((int(m.group(1)) for p in folder.iterdir() if (m := pat.fullmatch(p.name))), default=0) + 1
    # Write to an adjacent temporary file and reserve a unique slot before replacing it.
    with tempfile.NamedTemporaryFile(prefix=".cgzg-", suffix=".tmp", dir=folder, delete=False) as handle:
        temp = Path(handle.name)
    reserved = None
    try:
        save_file(tensors, str(temp), metadata=meta)
        while True:
            path = folder / f"{prefix}_{index:05d}.safetensors"
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                index += 1
                continue
            os.close(fd)
            reserved = path
            break
        os.replace(temp, reserved)
    except BaseException:
        if reserved is not None:
            reserved.unlink(missing_ok=True)
        raise
    finally:
        temp.unlink(missing_ok=True)
    return str(path), index


def load_latent(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        fmt = meta.get("format")
        # Explicit compatibility with the previous H3 Motion Context's video/audio files.
        if fmt not in (FORMAT, "h3_motion_context_av_v1"):
            raise ValueError(f"Unsupported H3 latent file format: {fmt!r}; use Cgzg or H3 Motion Context AV files")
        names = [name for name in ("video", "audio") if name in keys]
        if not names or (fmt == "h3_motion_context_av_v1" and len(names) != 2):
            raise ValueError("H3 latent file missing stream data")
        parts = [f.get_tensor(name) for name in names]
        streams = unpack(parts)
        if list(streams) != names:
            raise ValueError("H3 stored stream names do not match shapes")
        validate_clip(streams)
        masks = {name: f.get_tensor(f"mask_{name}") for name in names if f"mask_{name}" in keys}
    extra = json.loads(meta.get("extra_json", "{}")) if fmt == FORMAT else {}
    if not isinstance(extra, dict):
        raise ValueError("Invalid H3 metadata")
    extra.pop("samples", None)
    extra.pop("noise_mask", None)
    extra["samples"] = pack(streams)
    if masks:
        # Require complete AV mask semantics; missing masks default to all-generative.
        extra["noise_mask"] = pack({name: normal_mask(t, masks.get(name)) for name, t in streams.items()})
    return extra
