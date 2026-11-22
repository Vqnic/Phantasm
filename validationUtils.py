import hashlib
from collections.abc import Mapping

import torch


def _computeSha256(filePath):
    hashObject = hashlib.sha256()
    with open(filePath, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hashObject.update(chunk)
    return hashObject.hexdigest().upper()


def _is_state_dict(value):
    if not isinstance(value, Mapping) or not value:
        return False
    return all(isinstance(name, str) and isinstance(tensor, torch.Tensor) for name, tensor in value.items())
