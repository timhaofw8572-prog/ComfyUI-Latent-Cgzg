from .ltx25_latent_save import LTX25LatentSave
from .ltx25_latent_load import LTX25LatentLoad
from .ltx25_latent_continued import LTX25LatentContinued


NODE_CLASS_MAPPINGS = {
    "CgzgLTX25LatentSave": LTX25LatentSave,
    "CgzgLTX25LatentLoad": LTX25LatentLoad,
    "CgzgLTX25LatentContinued": LTX25LatentContinued,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CgzgLTX25LatentSave": "LTX2.5-Latent-Save",
    "CgzgLTX25LatentLoad": "LTX2.5-Latent-Load",
    "CgzgLTX25LatentContinued": "LTX2.5-Latent-Continued",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS"
]

print("[Latent-Cgzg] 节点包加载成功")