import json
import os
from functools import lru_cache

from torchvision import models as tvModels

from src.main import DATA_PATH

FEATURES_PATH = os.path.join(DATA_PATH, "features.json")

_WEIGHTS_REQUIRED_KEYS = ("builder", "input_shape", "num_classes")
_DATASET_REQUIRED_KEYS = ("loader", "folder", "shape", "classes", "count")
# Downloaded datasets are fetched from "url"; local datasets ("source": "local") are files the user
# places in data/datasets/<name>/ themselves and are listed in "local_files".
_DOWNLOADED_DATASET_REQUIRED_KEYS = ("url", "archive")
_LOCAL_DATASET_REQUIRED_KEYS = ("local_files",)


def _resolveTorchvisionWeights(spec):
    architecture = spec.get("architecture")
    if not architecture:
        raise RuntimeError("Torchvision weight entries must define an 'architecture'")
    try:
        weightsEnum = tvModels.get_model_weights(architecture)
        return architecture, weightsEnum[spec.get("weights", "DEFAULT")]
    except (ValueError, KeyError) as error:
        raise RuntimeError(f"Unknown torchvision architecture/weights: {architecture} / {spec.get('weights')}") from error


def _fillTorchvisionSpec(spec):
    # The class count, input size and normalization all come from torchvision's own weights metadata.
    _, weights = _resolveTorchvisionWeights(spec)
    preset = weights.transforms()
    cropSize = preset.crop_size[0] if isinstance(preset.crop_size, (list, tuple)) else preset.crop_size
    spec.setdefault("num_classes", len(weights.meta["categories"]))
    spec.setdefault("input_shape", [3, int(cropSize), int(cropSize)])
    # The short-side resize applied before the center crop differs between weights
    # (e.g. 256 for IMAGENET1K_V1, 232 for most IMAGENET1K_V2), so take it from the preset.
    resizeSize = preset.resize_size[0] if isinstance(preset.resize_size, (list, tuple)) else preset.resize_size
    spec.setdefault("resize_size", int(resizeSize))
    spec.setdefault("mean", [float(value) for value in preset.mean])
    spec.setdefault("std", [float(value) for value in preset.std])


@lru_cache(maxsize=2)
def _loadFeaturesForVersion(fileVersion):
    try:
        with open(FEATURES_PATH, "r", encoding="utf-8") as file:
            features = json.load(file)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not read {FEATURES_PATH}: {error}") from error

    models = features.get("supported_models")
    datasets = features.get("supported_test_datasets")
    for section, entries in (("supported_models", models), ("supported_test_datasets", datasets)):
        if not isinstance(entries, dict) or not entries:
            raise RuntimeError(f"features.json must define a non-empty '{section}' object")

    for name, entry in datasets.items():
        source = entry.get("source", "download")
        if source not in ("download", "local"):
            raise RuntimeError(f"features.json dataset '{name}' has unknown source '{source}' (use 'download' or 'local')")
        sourceKeys = _LOCAL_DATASET_REQUIRED_KEYS if source == "local" else _DOWNLOADED_DATASET_REQUIRED_KEYS
        missing = [key for key in _DATASET_REQUIRED_KEYS + sourceKeys if key not in entry]
        if missing:
            raise RuntimeError(f"features.json dataset '{name}' is missing: {', '.join(missing)}")
        if source == "local" and (not isinstance(entry["local_files"], list) or not entry["local_files"]):
            raise RuntimeError(f"features.json dataset '{name}' must list its files in a non-empty 'local_files' array")

    for modelName, entry in models.items():
        weightsByDataset = entry.get("weights_by_dataset")
        if not isinstance(weightsByDataset, dict) or not weightsByDataset:
            raise RuntimeError(f"features.json model '{modelName}' must define 'weights_by_dataset'")
        for datasetName, weightsSpec in weightsByDataset.items():
            if datasetName not in datasets:
                raise RuntimeError(f"features.json model '{modelName}' references unknown dataset '{datasetName}'")
            if weightsSpec.get("builder") == "torchvision":
                _fillTorchvisionSpec(weightsSpec)
            missing = [key for key in _WEIGHTS_REQUIRED_KEYS if key not in weightsSpec]
            if missing:
                raise RuntimeError(
                    f"features.json weights for '{modelName}' on '{datasetName}' are missing: {', '.join(missing)}"
                )
            if int(weightsSpec["num_classes"]) != int(datasets[datasetName]["classes"]):
                raise RuntimeError(
                    f"features.json weights for '{modelName}' on '{datasetName}' predict "
                    f"{weightsSpec['num_classes']} classes but the dataset has {datasets[datasetName]['classes']}"
                )
    return features


def _loadFeatures():
    # Keyed on the file's modification time so edits to features.json apply without restarting the app.
    try:
        fileVersion = os.stat(FEATURES_PATH).st_mtime_ns
    except OSError as error:
        raise RuntimeError(f"Could not read {FEATURES_PATH}: {error}") from error
    return _loadFeaturesForVersion(fileVersion)


def getSupportedModels():
    return _loadFeatures()["supported_models"]


def getSupportedDatasets():
    return _loadFeatures()["supported_test_datasets"]


def getModelNamesForDataset(datasetName):
    # Only models that have weights for the dataset can be evaluated on it.
    return [
        modelName
        for modelName, entry in getSupportedModels().items()
        if datasetName in entry["weights_by_dataset"]
    ]


def getModelDescription(modelName):
    models = getSupportedModels()
    if modelName not in models:
        raise ValueError(f"Unsupported model: {modelName}")
    return models[modelName].get("description", modelName)


def getModelSpec(modelName, datasetName):
    # The weights spec (builder, weights, input shape, classes, normalization) for this model on this dataset.
    models = getSupportedModels()
    if modelName not in models:
        raise ValueError(f"Unsupported model: {modelName}")
    getDatasetSpec(datasetName)
    weightsSpec = models[modelName]["weights_by_dataset"].get(datasetName)
    if weightsSpec is None:
        raise ValueError(f"{modelName} has no weights for {datasetName}")
    return weightsSpec


def getDatasetSpec(datasetName):
    datasets = getSupportedDatasets()
    if datasetName not in datasets:
        raise ValueError(f"Unsupported dataset: {datasetName}")
    return datasets[datasetName]


def isLocalDataset(datasetSpec):
    return datasetSpec.get("source", "download") == "local"


def getNormalization(modelSpec):
    # Weights without mean/std are fed raw [0, 1] pixels.
    if modelSpec.get("mean") and modelSpec.get("std"):
        return {"mean": list(modelSpec["mean"]), "std": list(modelSpec["std"])}
    return None


def checkCompatibility(modelName, datasetName):
    # Returns None when the model has weights for the dataset, otherwise a user-facing explanation.
    try:
        getModelSpec(modelName, datasetName)
    except ValueError as error:
        return str(error)
    return None
