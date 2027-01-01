from .h3_latent_io import load_latent, resolve_path, default_directory


class H3LatentLoad:
    CATEGORY = "Cgzg/H3"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "load"
    DESCRIPTION = "Load a numbered Cgzg H3 SafeTensors file or an explicit H3 Motion Context AV file."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"load_path": ("STRING", {"default": default_directory()}),
                             "filename_prefix": ("STRING", {"default": "H3"}),
                             "index": ("INT", {"default": 1, "min": 1, "max": 2147483647})}}

    @classmethod
    def IS_CHANGED(cls, load_path, filename_prefix, index):
        try:
            path = resolve_path(load_path, filename_prefix, index)
            st = path.stat()
            return f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}"
        except (OSError, ValueError):
            return float("nan")

    def load(self, load_path, filename_prefix, index):
        path = resolve_path(load_path, filename_prefix, index)
        print(f"[Cgzg H3] loading {path}")
        return (load_latent(path),)
