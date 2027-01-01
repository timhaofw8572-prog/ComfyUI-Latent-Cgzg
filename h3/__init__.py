from .h3_latent_save import H3LatentSave
from .h3_latent_load import H3LatentLoad
from .h3_latent_tail_continued import H3LatentTailContinued

NODE_CLASS_MAPPINGS = {
    "CgzgH3LatentSave": H3LatentSave,
    "CgzgH3LatentLoad": H3LatentLoad,
    "CgzgH3LatentTailContinued": H3LatentTailContinued,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CgzgH3LatentSave": "H3-Latent-Save",
    "CgzgH3LatentLoad": "H3-Latent-Load",
    "CgzgH3LatentTailContinued": "H3-Latent-Tail-Continued",
}
