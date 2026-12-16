import os
import json
import re
import torch

from safetensors.torch import save_file
from comfy.nested_tensor import NestedTensor


class LTX25LatentSave:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "save_path": (
                    "STRING",
                    {"default": "D:/Latent/"}
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "LTX25"}
                ),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "Cgzg/LTX2.5"
    OUTPUT_NODE = True
    

    def save(self, latent, save_path, filename_prefix):

        tensors = {}
        metadata = {}
        structure = {}
        extra_data = {}

        # 1. 遍历Latent
        for key, value in latent.items():

            # 2. 联合张量
            if isinstance(value, NestedTensor):

                parts = value.unbind()

                structure[key] = {
                    "type": "nested",
                    "count": len(parts)
                }

                for i, tensor in enumerate(parts):

                    name = f"{key}.{i}"

                    tensors[name] = (
                        tensor.detach().to(
                            device="cpu",
                            copy=True,
                            memory_format=torch.contiguous_format
                        )
                    )

            # 3. 普通张量
            elif isinstance(value, torch.Tensor):

                structure[key] = {
                    "type": "tensor"
                }

                tensors[key] = (
                    value.detach().to(
                        device="cpu",
                        copy=True,
                        memory_format=torch.contiguous_format
                    )
                )

            # 4. 非张量数据
            else:

                extra_data[key] = value

        # 5. 检查数据
        if "samples" not in structure:
            raise ValueError("未找到有效的samples张量")

        # 6. 元数据序列化
        metadata["format"] = "Cgzg-Latent"
        metadata["version"] = "1.0"

        metadata["structure"] = json.dumps(structure)
        metadata["extra_data"] = json.dumps(
            extra_data,
            ensure_ascii=False,
            allow_nan=False
        )

        # 7. 处理保存路径
        save_path = save_path.strip()
        filename_prefix = filename_prefix.strip()

        if not save_path:
            raise ValueError("保存路径不能为空")

        if not filename_prefix:
            raise ValueError("文件前缀不能为空")

        if any(c in filename_prefix for c in '\\/:*?"<>|'):
            raise ValueError("文件前缀包含非法字符")

        save_path = os.path.abspath(save_path)

        os.makedirs(save_path, exist_ok=True)

        # 获取已有文件
        files = os.listdir(save_path)

        # 匹配已有文件编号
        pattern = re.compile(
            rf"^{re.escape(filename_prefix)}_(\d+)\.safetensors$",
            re.IGNORECASE
        )

        max_number = 0

        for file in files:

            match = pattern.fullmatch(file)

            if match:
                number = int(match.group(1))

                max_number = max(max_number, number)

        # 生成下一次保存编号
        counter = max_number + 1

        filename = (
            f"{filename_prefix}_{counter:05d}.safetensors"
        )

        file_path = os.path.join(save_path, filename)

        # 打印路径，方便调试
        print(f"[Cgzg] 保存目录: {save_path}")
        print(f"[Cgzg] 文件名称: {filename}")
        print(f"[Cgzg] 完整路径: {file_path}")

        # 保存Latent文件
        save_file(
            tensors,
            file_path,
            metadata=metadata
        )

        print(f"[Cgzg] Latent保存成功: {file_path}")

        for key, tensor in tensors.items():
            print(
                f"[Cgzg] {key}: "
                f"shape={tensor.shape}, "
                f"dtype={tensor.dtype}"
            )

        return ()