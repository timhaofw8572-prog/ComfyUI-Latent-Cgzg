from .h3_latent_save import H3LatentSave
from .h3_latent_load import H3LatentLoad
from .h3_latent_continued import H3LatentContinued

NODE_CLASS_MAPPINGS = {
    "CgzgH3LatentSave": H3LatentSave,
    "CgzgH3LatentLoad": H3LatentLoad,
    "CgzgH3LatentContinued": H3LatentContinued,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CgzgH3LatentSave": "H3-Latent-Save",
    "CgzgH3LatentLoad": "H3-Latent-Load",
    "CgzgH3LatentContinued": "H3-Latent-Continued",
}
