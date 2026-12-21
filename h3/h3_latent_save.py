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
                             "filename_prefix": ("STRING", {"default": "H3"})}}

    def save(self, latent, save_path, filename_prefix):
        path, index = save_latent(latent, save_path, filename_prefix)
        print(f"[Cgzg H3] saved {path}")
        return (path, index)
