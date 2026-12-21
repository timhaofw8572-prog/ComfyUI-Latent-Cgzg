"""LTX25 Save node interface; persistence lives in ltx25_latent_io."""
from .ltx25_latent_io import save_latent


class LTX25LatentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",),
                             "save_path": ("STRING", {"default": "D:/Latent/"}),
                             "filename_prefix": ("STRING", {"default": "LTX25"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "Cgzg/LTX2.5"
    OUTPUT_NODE = True

    def save(self, latent, save_path, filename_prefix):
        save_latent(latent, save_path, filename_prefix)
        return ()
