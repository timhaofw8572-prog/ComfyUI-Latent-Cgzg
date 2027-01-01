"""LTX25 numbered SafeTensors persistence (Cgzg-Latent format 1.0)."""
import json
import os
import re
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from ..numbered_save import save_numbered
from comfy.nested_tensor import NestedTensor


def normalize_path_input(path):
    """Accept bare paths or one matching pair of outer ASCII quotes."""
    path = path.strip()
    if len(path) >= 2 and path[0] in ('"', "'") and path[-1] == path[0]:
        path = path[1:-1]
    return path


def validate_path(path, prefix, *, loading=False):
    path, prefix = normalize_path_input(path), prefix.strip()
    if not path.strip():
        raise ValueError("读取路径不能为空" if loading else "保存路径不能为空")
    if not prefix:
        raise ValueError("文件前缀不能为空")
    if any(c in prefix for c in '\\/:*?"<>|'):
        raise ValueError("文件前缀包含非法字符")
    return os.path.abspath(path), prefix


def numbered_path(path, prefix, index):
    return os.path.join(path, f"{prefix}_{index:05d}.safetensors")


def find_file(load_path, filename_prefix, index):
    path, prefix = validate_path(load_path, filename_prefix, loading=True)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"文件夹不存在: {path}")
    file_path = numbered_path(path, prefix, index)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Latent文件不存在: {file_path}")
    return file_path


def tensor_cpu(tensor):
    return tensor.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)


def serialize(latent):
    tensors, structure, extra_data = {}, {}, {}
    for key, value in latent.items():
        # The denoising mask is temporary; the next continuation builds its own.
        if key == "noise_mask":
            continue
        if isinstance(value, NestedTensor):
            parts = value.unbind()
            structure[key] = {"type": "nested", "count": len(parts)}
            for i, tensor in enumerate(parts):
                tensors[f"{key}.{i}"] = tensor_cpu(tensor)
        elif isinstance(value, torch.Tensor):
            structure[key] = {"type": "tensor"}
            tensors[key] = tensor_cpu(value)
        else:
            extra_data[key] = value
    if "samples" not in structure:
        raise ValueError("未找到有效的samples张量")
    metadata = {"format": "Cgzg-Latent", "version": "1.0",
                "structure": json.dumps(structure),
                "extra_data": json.dumps(extra_data, ensure_ascii=False, allow_nan=False)}
    return tensors, metadata


def save_latent(latent, save_path, filename_prefix, save_index=0, overwrite_existing=False):
    tensors, metadata = serialize(latent)
    path, prefix = validate_path(save_path, filename_prefix)
    os.makedirs(path, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.safetensors$", re.IGNORECASE)
    file_path, number = save_numbered(path, prefix, pattern, save_index, overwrite_existing,
                                     lambda temp: save_file(tensors, temp, metadata=metadata))
    print(f"[Cgzg] 保存目录: {path}")
    print(f"[Cgzg] 文件名称: {os.path.basename(file_path)}")
    print(f"[Cgzg] 完整路径: {file_path}")
    print(f"[Cgzg] Latent保存成功: {file_path}")
    for key, tensor in tensors.items():
        print(f"[Cgzg] {key}: shape={tensor.shape}, dtype={tensor.dtype}")
    return file_path


def load_latent(file_path):
    tensors = {}
    with safe_open(file_path, framework="pt", device="cpu") as f:
        metadata = f.metadata()
        if metadata is None:
            raise ValueError("文件缺少metadata")
        if metadata.get("format") != "Cgzg-Latent":
            raise ValueError("不是Cgzg Latent文件")
        if metadata.get("version") != "1.0":
            raise ValueError("不支持的Latent文件版本")
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    structure = json.loads(metadata["structure"])
    latent = json.loads(metadata["extra_data"]).copy()
    for key, info in structure.items():
        if info["type"] == "nested":
            latent[key] = NestedTensor(tuple(tensors[f"{key}.{i}"] for i in range(info["count"])))
        elif info["type"] == "tensor":
            latent[key] = tensors[key]
        else:
            raise ValueError(f"未知张量结构: {info['type']}")
    if "samples" not in latent:
        raise ValueError("文件缺少samples数据")
    print(f"[Cgzg] Latent读取成功: {file_path}")
    for key, tensor in tensors.items():
        print(f"[Cgzg] {key}: shape={tensor.shape}, dtype={tensor.dtype}")
    return latent

# CGZG explicit save index v1
