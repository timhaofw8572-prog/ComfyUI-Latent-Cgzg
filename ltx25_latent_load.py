
import os
import json

from safetensors import safe_open
from comfy.nested_tensor import NestedTensor


class LTX25LatentLoad:

    # 1. 定义节点输入接口
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "load_path": (
                    "STRING",
                    {"default": "D:/Latent/"}
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "LTX25"}
                ),
                "index": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 2147483647,
                        "step": 1
                    }
                ),
            }
        }

    # 2. 定义节点输出接口
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)

    FUNCTION = "load"
    CATEGORY = "Cgzg/LTX2.5"

    # 3. 正则表达式查找文件
    @staticmethod
    def find_file(load_path, filename_prefix, index):

        load_path = load_path.strip()
        filename_prefix = filename_prefix.strip()

        if not load_path:
            raise ValueError("读取路径不能为空")

        if not filename_prefix:
            raise ValueError("文件前缀不能为空")

        if any(c in filename_prefix for c in '\\/:*?"<>|'):
            raise ValueError("文件前缀包含非法字符")

        load_path = os.path.abspath(load_path)

        if not os.path.isdir(load_path):
            raise FileNotFoundError(
                f"文件夹不存在: {load_path}"
            )

        # 生成标准文件名
        filename = (
            f"{filename_prefix}_{index:05d}.safetensors"
        )

        # 拼接完整路径
        file_path = os.path.join(load_path, filename)

        # 检查文件是否存在
        if not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"Latent文件不存在: {file_path}"
            )

        return file_path

    # 4. Latent读取函数
    def load(self, load_path, filename_prefix, index):

        # 4.1 获取完整文件路径
        file_path = self.find_file(
            load_path,
            filename_prefix,
            index
        )

        # 4.2 读取Safetensors文件
        tensors = {}

        with safe_open(
            file_path,
            framework="pt",
            device="cpu"
        ) as f:

            metadata = f.metadata()

            # 检查文件格式
            if metadata is None:
                raise ValueError("文件缺少metadata")

            if metadata.get("format") != "Cgzg-Latent":
                raise ValueError("不是Cgzg Latent文件")

            if metadata.get("version") != "1.0":
                raise ValueError("不支持的Latent文件版本")

            for key in f.keys():
                tensors[key] = f.get_tensor(key)

        # 4.3 解析元数据
        structure = json.loads(
            metadata["structure"]
        )

        extra_data = json.loads(
            metadata["extra_data"]
        )

        latent = extra_data.copy()

        # 4.4 恢复Latent数据结构
        for key, info in structure.items():

            # 恢复联合张量
            if info["type"] == "nested":

                parts = []

                for i in range(info["count"]):

                    name = f"{key}.{i}"

                    parts.append(tensors[name])

                latent[key] = NestedTensor(tuple(parts))

            # 恢复普通张量
            elif info["type"] == "tensor":

                latent[key] = tensors[key]

            else:

                raise ValueError(
                    f"未知张量结构: {info['type']}"
                )

        # 4.5 检查恢复结果
        if "samples" not in latent:
            raise ValueError("文件缺少samples数据")

        # 4.6 输出调试日志
        print(f"[Cgzg] Latent读取成功: {file_path}")

        for key, tensor in tensors.items():

            print(
                f"[Cgzg] {key}: "
                f"shape={tensor.shape}, "
                f"dtype={tensor.dtype}"
            )

        # 4.7 输出Latent
        return (latent,)

    # 5. 文件缓存检测
    @classmethod
    def IS_CHANGED(cls, load_path, filename_prefix, index):

        try:

            file_path = cls.find_file(
                load_path,
                filename_prefix,
                index
            )

            stat = os.stat(file_path)

            return (
                f"{file_path}:"
                f"{stat.st_mtime_ns}:"
                f"{stat.st_size}"
            )

        except (FileNotFoundError, ValueError):

            return float("nan")
