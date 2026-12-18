# checkpoint.py
# A checkpoint is a save file for the model.
# It holds the weights the model has learned so far.
# If the window closes, or the computer has a problem,
# we can open this file and keep learning the next day.

import os

import torch


def save_checkpoint(path, payload):
    """Write the save file in a safe way.

    We write a temp file first, then swap it into place.
    That way a crash in the middle does not leave a half-saved file.
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    # The .tmp file is the rough draft. The real name is the finished copy.
    temp_path = path + ".tmp"
    torch.save(payload, temp_path)
    os.replace(temp_path, path)


def load_checkpoint(path):
    """Open a save file. Return None if there is no save yet."""
    if not path or not os.path.exists(path):
        return None
    # weights_only=False because this file also stores word lists and settings,
    # not just number grids. We wrote the file ourselves.
    return torch.load(path, map_location="cpu", weights_only=False)


def checkpoint_matches(saved, files, config):
    """Check that a save file belongs to this same lesson.

    Same text files and same model size means we can keep going.
    If the user picked different files or a different size,
    the old save does not fit.
    """
    if not saved:
        return False
    if list(saved.get("files") or []) != list(files):
        return False
    saved_config = saved.get("config") or {}
    for key, value in config.items():
        if saved_config.get(key) != value:
            return False
    return True
