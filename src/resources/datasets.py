import inspect
import os
import re
import shutil
import tarfile
import urllib.request
import zipfile
from functools import lru_cache

from torch.utils.data import DataLoader
from torchvision import datasets as tvDatasets
from torchvision import models as tvModels
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder
from torchvision.models import ResNet18_Weights

from src.resources import catalog

CENTER_CROP_RATIO = 0.875


def getDatasetNames():
    return list(catalog.getSupportedDatasets().keys())


def _datasetDirectory(datasetsRoot, datasetName):
    return os.path.join(datasetsRoot, re.sub(r"[^a-z0-9]", "", datasetName.lower()))


def _validateArguments(datasetsRoot, numWorkers):
    if not isinstance(datasetsRoot, str) or not datasetsRoot.strip():
        raise ValueError("A valid datasets directory path is required")
    if not isinstance(numWorkers, int) or numWorkers < 0:
        raise ValueError("numWorkers must be a non-negative integer")


def _downloadFile(url, destinationPath, progressCallback, label):
    partialPath = destinationPath + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(partialPath, "wb") as outputFile:
        totalBytes = int(response.headers.get("Content-Length") or 0)
        downloadedBytes = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            outputFile.write(chunk)
            downloadedBytes += len(chunk)
            if progressCallback and totalBytes > 0:
                progressCallback(
                    min(downloadedBytes / totalBytes, 1.0),
                    f"Downloading {label}: {downloadedBytes / 1e6:.0f} / {totalBytes / 1e6:.0f} MB",
                )
    os.replace(partialPath, destinationPath)


def _extractArchive(archivePath, destination):
    lowerName = archivePath.lower()
    if lowerName.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archivePath, "r:*") as archive:
            archive.extractall(destination)
    elif lowerName.endswith(".zip"):
        with zipfile.ZipFile(archivePath) as archive:
            archive.extractall(destination)
    else:
        raise ValueError(f"Unsupported archive type: {archivePath}")


def _isArchive(fileName):
    return fileName.lower().endswith((".tar.gz", ".tgz", ".tar", ".zip"))


def getDatasetDirectory(datasetName, datasetsRoot):
    # Where a dataset's files live (and where users place the files of a local dataset).
    return _datasetDirectory(datasetsRoot, datasetName)


def getLocalDatasetProblem(datasetName, datasetsRoot):
    # For a local dataset ("source": "local" in features.json), returns a user-facing explanation of which
    # files are missing, or None when it is ready to use. Downloaded datasets always return None.
    # A local dataset is ready when its "folder" exists (already prepared) or every "local_files" entry is present.
    spec = catalog.getDatasetSpec(datasetName)
    if not catalog.isLocalDataset(spec):
        return None
    datasetRoot = _datasetDirectory(datasetsRoot, datasetName)
    if os.path.exists(os.path.join(datasetRoot, spec["folder"])):
        return None
    missing = [name for name in spec["local_files"] if not os.path.exists(os.path.join(datasetRoot, name))]
    if not missing:
        return None
    instructions = spec.get("local_instructions") or f"{datasetName} is not downloaded automatically."
    downloadPage = f" Get them from {spec['download_page']}." if spec.get("download_page") else ""
    return (
        f"{instructions} Place these files in {datasetRoot}: {', '.join(missing)}.{downloadPage}"
    )


def ensureDatasetDownloaded(datasetName, datasetsRoot, progressCallback=None):
    # progressCallback(fraction, text) is called while downloading; does nothing if the data already exists.
    # spec["folder"] is the path (a folder, or a single file for plain downloads like .mat) that exists once ready.
    # Local datasets are never downloaded: this only checks that the user has placed their files.
    spec = catalog.getDatasetSpec(datasetName)
    _validateArguments(datasetsRoot, 0)

    datasetRoot = _datasetDirectory(datasetsRoot, datasetName)
    readyPath = os.path.join(datasetRoot, spec["folder"])
    if os.path.exists(readyPath):
        return
    if catalog.isLocalDataset(spec):
        problem = getLocalDatasetProblem(datasetName, datasetsRoot)
        if problem:
            raise RuntimeError(problem)
        if progressCallback:
            progressCallback(1.0, f"Preparing {datasetName} (the first use can take several minutes)...")
        return

    try:
        os.makedirs(datasetRoot, exist_ok=True)
        archivePath = os.path.join(datasetRoot, spec["archive"])
        if not _isArchive(spec["archive"]):
            # Plain file (e.g. SVHN's .mat): the download itself is the dataset.
            _downloadFile(spec["url"], archivePath, progressCallback, datasetName)
            return
        for attempt in range(2):
            if not os.path.isfile(archivePath):
                _downloadFile(spec["url"], archivePath, progressCallback, datasetName)
            if progressCallback:
                progressCallback(1.0, f"Extracting {datasetName}...")
            try:
                _extractArchive(archivePath, datasetRoot)
                break
            except (EOFError, OSError, tarfile.TarError, zipfile.BadZipFile):
                # A leftover archive from an interrupted download is corrupt: discard it and download again once.
                os.remove(archivePath)
                shutil.rmtree(readyPath, ignore_errors=True)
                if attempt == 1:
                    raise
        os.remove(archivePath)
    except Exception as error:
        raise RuntimeError(
            f"Failed to download or extract the {datasetName} test dataset ({error}). "
            f"Check your internet connection, delete data/datasets/{os.path.basename(datasetRoot)}, and try again."
        ) from error


class _ToChannels:
    # Converts a PIL image to the channel count the model expects (1 -> "L", 3 -> "RGB"), so
    # grayscale, palette, RGBA or CMYK images never reach a model with the wrong number of channels.
    # Picklable (unlike a lambda) so DataLoader worker processes can use it on Windows.
    _MODES = {1: "L", 3: "RGB"}

    def __init__(self, channels):
        if channels not in self._MODES:
            raise ValueError(f"Unsupported channel count {channels}; models must take 1 or 3 channels")
        self.mode = self._MODES[channels]

    def __call__(self, image):
        return image if image.mode == self.mode else image.convert(self.mode)

    def __repr__(self):
        # Shown in each run's recorded preprocessing pipeline.
        return f"ToChannels(mode={self.mode!r})"


def _buildTransform(nativeShape, targetShape, cropToTarget, resizeSize=None):
    channels, height, width = int(targetShape[0]), int(targetShape[1]), int(targetShape[2])
    steps = [_ToChannels(channels)]
    if cropToTarget:
        # Resize the short side, then center-crop. resizeSize comes from the model's weights when known
        # (torchvision presets differ: 256 for V1 weights, 232 for most V2); otherwise use the classic 0.875 ratio.
        shortSide = int(resizeSize) if resizeSize else round(max(height, width) / CENTER_CROP_RATIO)
        steps += [transforms.Resize(shortSide), transforms.CenterCrop((height, width))]
    elif (height, width) != (int(nativeShape[1]), int(nativeShape[2])):
        steps.append(transforms.Resize((height, width)))
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)


def _loadCifar(datasetClass, testFileName):
    def load(datasetRoot, spec, targetShape, resizeSize=None):
        if not os.path.isfile(os.path.join(datasetRoot, spec["folder"], testFileName)):
            raise FileNotFoundError(
                f"{datasetClass.__name__} files are missing. "
                f"Delete data/datasets/{os.path.basename(datasetRoot)} and reload the dataset."
            )
        try:
            dataset = datasetClass(
                root=datasetRoot,
                train=False,
                download=False,
                transform=_buildTransform(spec["shape"], targetShape, cropToTarget=False),
            )
        except Exception as error:
            raise RuntimeError(
                f"Failed to load {datasetClass.__name__}. "
                f"Delete data/datasets/{os.path.basename(datasetRoot)} and reload the dataset."
            ) from error
        return dataset, list(dataset.classes)

    return load


class _FolderToClassIndex:
    # Picklable (unlike a lambda) so DataLoader worker processes can use it on Windows.
    def __init__(self, classIndices):
        self.classIndices = classIndices

    def __call__(self, target):
        return self.classIndices[target]


def _loadImageNetV2(datasetRoot, spec, targetShape, resizeSize=None):
    extractedPath = os.path.join(datasetRoot, spec["folder"])
    if not os.path.isdir(extractedPath):
        raise FileNotFoundError(
            f"ImageNet V2 files are missing. Delete data/datasets/{os.path.basename(datasetRoot)} and reload the dataset."
        )
    try:
        dataset = ImageFolder(
            extractedPath,
            transform=_buildTransform(spec["shape"], targetShape, cropToTarget=True, resizeSize=resizeSize),
        )
    except Exception as error:
        raise RuntimeError("Failed to read the ImageNet V2 dataset files") from error

    # Class folders are named by ImageNet class index ("0".."999"); ImageFolder orders them
    # lexicographically, so remap its targets to the real class indices.
    dataset.target_transform = _FolderToClassIndex([int(folderName) for folderName in dataset.classes])
    return dataset, list(ResNet18_Weights.IMAGENET1K_V1.meta["categories"])


def _acceptsDownloadArgument(datasetClass):
    # Some torchvision datasets (e.g. ImageNet, which can only be provided locally) take no "download" argument.
    return "download" in inspect.signature(datasetClass.__init__).parameters


def _classNamesFromWeights(weightsName):
    # e.g. "ResNet18_Weights.IMAGENET1K_V1": readable class names in the index order those weights predict.
    try:
        return list(tvModels.get_weight(weightsName).meta["categories"])
    except (ValueError, KeyError, AttributeError) as error:
        raise ValueError(f"Unknown torchvision weights for class names: {weightsName}") from error


def _loadTorchvisionDataset(datasetRoot, spec, targetShape, resizeSize=None):
    # Generic loader: any torchvision dataset that accepts (root, transform=..., **kwargs) can be added from
    # features.json alone via "torchvision_class" and optional "torchvision_kwargs". Class names come from
    # "class_names", else "class_names_from_weights", else the dataset's own "classes".
    className = spec.get("torchvision_class")
    datasetClass = getattr(tvDatasets, str(className), None)
    if datasetClass is None:
        raise ValueError(f"Unknown torchvision dataset class: {className}")
    keywordArguments = dict(spec.get("torchvision_kwargs", {}))
    if _acceptsDownloadArgument(datasetClass):
        keywordArguments["download"] = False
    try:
        dataset = datasetClass(
            root=datasetRoot,
            transform=_buildTransform(
                spec["shape"], targetShape, cropToTarget=bool(spec.get("crop_to_target")), resizeSize=resizeSize
            ),
            **keywordArguments,
        )
    except Exception as error:
        hint = (
            f"Check the files in {datasetRoot} ({error})."
            if catalog.isLocalDataset(spec)
            else f"Delete data/datasets/{os.path.basename(datasetRoot)} and reload the dataset."
        )
        raise RuntimeError(f"Failed to load {className}. {hint}") from error

    classNames = spec.get("class_names")
    if not classNames and spec.get("class_names_from_weights"):
        classNames = _classNamesFromWeights(spec["class_names_from_weights"])
    classNames = classNames or list(getattr(dataset, "classes", None) or [])
    if not classNames:
        classNames = [str(index) for index in range(int(spec["classes"]))]
    return dataset, [str(name) for name in classNames]


_DATASET_LOADERS = {
    "cifar10": _loadCifar(CIFAR10, "test_batch"),
    "cifar100": _loadCifar(CIFAR100, "test"),
    "imagenetv2": _loadImageNetV2,
    "torchvision": _loadTorchvisionDataset,
}


@lru_cache(maxsize=2)
def loadTestLoader(datasetName, datasetsRoot, imageShape=None, batchSize=64, numWorkers=0, resizeSize=None):
    # imageShape is the (channels, height, width) images are resized to; defaults to the dataset's own shape.
    # resizeSize is the short-side resize before the center crop on crop datasets (from the model's weights).
    # It is an argument so it is part of the cache key: models sharing a 224 input but needing different
    # resizes (ResNet-18 V1: 256, RegNet V2: 232) must not share a cached loader.
    spec = catalog.getDatasetSpec(datasetName)
    datasetLoader = _DATASET_LOADERS.get(spec["loader"])
    if datasetLoader is None:
        raise ValueError(f"Unknown loader '{spec['loader']}' for dataset: {datasetName}")
    _validateArguments(datasetsRoot, numWorkers)

    targetShape = tuple(imageShape) if imageShape else tuple(spec["shape"])
    if len(targetShape) != 3 or min(targetShape) <= 0:
        raise ValueError("imageShape must be (channels, height, width)")
    if resizeSize is not None and int(resizeSize) < max(int(targetShape[1]), int(targetShape[2])):
        raise ValueError("resizeSize must be at least the crop height and width")

    dataset, classNames = datasetLoader(
        _datasetDirectory(datasetsRoot, datasetName), spec, targetShape, resizeSize
    )

    if len(dataset) == 0:
        raise ValueError(f"{datasetName} test dataset loaded but contains no images")
    if len(classNames) != int(spec["classes"]):
        raise ValueError(
            f"{datasetName} has {len(classNames)} classes but features.json declares {spec['classes']}"
        )

    try:
        loader = DataLoader(
            dataset,
            batch_size=batchSize,
            num_workers=numWorkers,
            shuffle=False,
        )
    except Exception as error:
        raise RuntimeError(f"Failed to create a DataLoader for {datasetName}") from error

    return dataset, loader, classNames
