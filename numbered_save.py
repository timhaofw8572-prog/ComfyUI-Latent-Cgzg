"""Shared numbered SafeTensors destination handling; no model dependencies."""
import operator
import os
import tempfile
from pathlib import Path

MAX_INDEX = 2147483647

def save_numbered(folder, prefix, pattern, index, overwrite_existing, write):
    """write(path: str) writes the payload; return (absolute path string, index)."""
    index = operator.index(index)
    if not 0 <= index <= MAX_INDEX:
        raise ValueError("save_index must be between 0 and 2147483647")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    auto = index == 0
    if auto:
        index = max((int(m.group(1)) for p in folder.iterdir()
                     if (m := pattern.fullmatch(p.name))), default=0) + 1
    if index > MAX_INDEX:
        raise OverflowError("No valid automatic save index remains")
    destination = folder / f"{prefix}_{index:05d}.safetensors"
    if not auto and not overwrite_existing and os.path.lexists(destination):
        raise FileExistsError(f"Latent index already exists: {destination}. Enable overwrite_existing or choose another save_index.")
    # Complete the file before reserving a slot or replacing an old file.
    with tempfile.NamedTemporaryFile(prefix=".cgzg-", suffix=".tmp",
                                     dir=folder, delete=False) as handle:
        temp = Path(handle.name)
    reserved = None
    try:
        write(str(temp))
        if not auto and overwrite_existing:
            os.replace(temp, destination)
        else:
            while True:
                destination = folder / f"{prefix}_{index:05d}.safetensors"
                try:
                    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except FileExistsError:
                    if not auto:
                        raise FileExistsError(f"Latent index already exists: {destination}. Enable overwrite_existing or choose another save_index.") from None
                    index += 1
                    if index > MAX_INDEX:
                        raise OverflowError("No valid automatic save index remains")
                    continue
                reserved = destination
                os.close(fd)
                break
            os.replace(temp, destination)
            reserved = None
    finally:
        if reserved is not None:
            reserved.unlink(missing_ok=True)
        temp.unlink(missing_ok=True)
    return str(destination), index
