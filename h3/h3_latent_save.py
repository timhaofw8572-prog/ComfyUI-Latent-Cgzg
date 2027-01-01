from .h3_latent_io import save_latent, default_directory


class H3LatentSave:
    CATEGORY = "Cgzg/H3"
    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("saved_path", "index")
    OUTPUT_NODE = True
    FUNCTION = "save"
    DESCRIPTION = "Save native H3 video/audio latents without quantization to numbered SafeTensors files."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",),
                             "save_path": ("STRING", {"default": default_directory()}),
                             "filename_prefix": ("STRING", {"default": "H3"}),
                             "save_index": ("INT", {"default": 0, "min": 0, "max": 2147483647, "step": 1, "tooltip": "0 = automatic; 1 or more = exact file index."}),
                             "overwrite_existing": ("BOOLEAN", {"default": False, "tooltip": "Only for an explicit index; replace the existing file if enabled."})}}

    def save(self, latent, save_path, filename_prefix, save_index=0, overwrite_existing=False):
        path, index = save_latent(latent, save_path, filename_prefix, save_index, overwrite_existing)
        print(f"[Cgzg H3] saved {path}")
        return (path, index)

# CGZG explicit save index v1
