import hashlib
import io
import pickle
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


def _contains_state_dict(value):
    if _is_state_dict(value):
        return True
    if not isinstance(value, Mapping):
        return False

    for key in ("state_dict", "model_state_dict", "model"):
        if _is_state_dict(value.get(key)):
            return True
    return False


def validatePytorchModel(modelBytes):
    # Raise ValueError unless bytes contain a TorchScript model or tensor state dict.
    if not isinstance(modelBytes, bytes) or not modelBytes:
        raise ValueError("The selected file is empty or could not be read")

    modelFile = io.BytesIO(modelBytes)
    try:
        torch.jit.load(modelFile, map_location="cpu")
        return
    except RuntimeError:
        modelFile.seek(0)

    try:
        checkpoint = torch.load(modelFile, map_location="cpu", weights_only=True)
    except (EOFError, OSError, pickle.UnpicklingError, RuntimeError, ValueError) as error:
        raise ValueError(
            "This is not a supported PyTorch file. Choose a TorchScript model "
            "or a tensor-only state-dict checkpoint."
        ) from error

    if not _contains_state_dict(checkpoint):
        raise ValueError(
            "This PyTorch file does not contain a supported state dict. "
            "Choose a tensor-only state-dict checkpoint."
        )