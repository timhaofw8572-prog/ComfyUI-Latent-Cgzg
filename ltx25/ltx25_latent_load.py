"""LTX25 Load node interface and file cache key."""
import os
from .ltx25_latent_io import find_file, load_latent


class LTX25LatentLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"load_path": ("STRING", {"default": "D:/Latent/"}),
                             "filename_prefix": ("STRING", {"default": "LTX25"}),
                             "index": ("INT", {"default": 1, "min": 1, "max": 2147483647, "step": 1})}}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "load"
    CATEGORY = "Cgzg/LTX2.5"
    find_file = staticmethod(find_file)

    def load(self, load_path, filename_prefix, index):
        return (load_latent(self.find_file(load_path, filename_prefix, index)),)

    @classmethod
    def IS_CHANGED(cls, load_path, filename_prefix, index):
        try:
            path = cls.find_file(load_path, filename_prefix, index)
            stat = os.stat(path)
            return f"{path}:{stat.st_mtime_ns}:{stat.st_size}"
        except (FileNotFoundError, ValueError):
            return float("nan")
