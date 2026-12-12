import copy
import hashlib
import platform
from importlib import metadata

import torch

from src.resources import catalog

# Distribution names as pip knows them; each is recorded with its installed version, or None if absent.
_RECORDED_PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "Pillow",
    "adversarial-robustness-toolbox",
    "foolbox",
    "cleverhans",
    "autoattack",
    "streamlit",
)


def _packageVersion(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _fileSha256(path):
    try:
        with open(path, "rb") as file:
            return hashlib.sha256(file.read()).hexdigest().upper()
    except OSError:
        return None


def _modelRecord(modelName, datasetName, modelInfo):
    spec = catalog.getModelSpec(modelName, datasetName)
    record = {
        "name": modelName,
        "description": catalog.getModelDescription(modelName),
        "spec": copy.deepcopy(spec),
        # SHA-256 of the checkpoint file actually loaded (None for torchvision weights, identified below).
        "checkpointSha256": modelInfo.get("checkpointSha256"),
    }
    if spec.get("builder") == "torchvision":
        architecture, weights = catalog._resolveTorchvisionWeights(spec)
        # torchvision verifies the download against the hash embedded in this URL's file name.
        record["torchvisionWeights"] = {
            "architecture": architecture,
            "weights": str(weights),
            "url": weights.url,
        }
    return record


def buildRunProvenance(modelName, datasetName, modelInfo, dataset):
    # Everything needed to tell later exactly what a run evaluated: the features.json entries as they were,
    # the weights actually loaded, the exact preprocessing pipeline, and the software and hardware used.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "model": _modelRecord(modelName, datasetName, modelInfo),
        "dataset": {
            "name": datasetName,
            "spec": copy.deepcopy(catalog.getDatasetSpec(datasetName)),
        },
        "preprocessing": {
            "transform": repr(getattr(dataset, "transform", None)),
            "inputShape": list(modelInfo.get("inputShape") or []),
            "normalization": copy.deepcopy(modelInfo.get("normalization")),
        },
        "featuresJsonSha256": _fileSha256(catalog.FEATURES_PATH),
        "software": {
            "python": platform.python_version(),
            **{name: _packageVersion(name) for name in _RECORDED_PACKAGES},
        },
        "hardware": {
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "cuda": torch.version.cuda,
            "platform": platform.platform(),
        },
    }
