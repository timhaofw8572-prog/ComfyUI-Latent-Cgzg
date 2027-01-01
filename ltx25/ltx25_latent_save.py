"""LTX25 Save node interface; persistence lives in ltx25_latent_io."""
from .ltx25_latent_io import save_latent


class LTX25LatentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",),
                             "save_path": ("STRING", {"default": "D:/Latent/"}),
                             "filename_prefix": ("STRING", {"default": "LTX25"}),
                             "save_index": ("INT", {"default": 0, "min": 0, "max": 2147483647, "step": 1, "tooltip": "0 = automatic; 1 or more = exact file index."}),
                             "overwrite_existing": ("BOOLEAN", {"default": False, "tooltip": "Only for an explicit index; replace the existing file if enabled."})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "Cgzg/LTX2.5"
    OUTPUT_NODE = True

    def save(self, latent, save_path, filename_prefix, save_index=0, overwrite_existing=False):
        save_latent(latent, save_path, filename_prefix, save_index, overwrite_existing)
        return ()

# CGZG explicit save index v1
