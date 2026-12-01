import os

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models as tvModels

import utils.featuresUtils as featuresUtils
import utils.validationUtils as validationUtils

DATA_PATH = featuresUtils.DATA_PATH


class _NormalizedModel(torch.nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def _conv3x3(inPlanes, outPlanes, stride=1, groups=1, dilation=1):
    return nn.Conv2d(
        inPlanes,
        outPlanes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def _conv1x1(inPlanes, outPlanes, stride=1):
    return nn.Conv2d(inPlanes, outPlanes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, baseWidth=64, dilation=1):
        super().__init__()
        if groups != 1 or baseWidth != 64:
            raise ValueError("BasicBlock only supports groups=1 and baseWidth=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 is not supported in BasicBlock")

        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class Cifar10ResNet(nn.Module):
    def __init__(self, layers, numClasses=10):
        super().__init__()
        self.inplanes = 64

        # CIFAR-10 stem: 3x3 conv, stride=1, padding=1
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._makeLayer(64, layers[0], stride=1)
        self.layer2 = self._makeLayer(128, layers[1], stride=2)
        self.layer3 = self._makeLayer(256, layers[2], stride=2)
        self.layer4 = self._makeLayer(512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, numClasses)

    def _makeLayer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes, stride),
                nn.BatchNorm2d(planes),
            )

        layers = [BasicBlock(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class _RegNetXTransform(nn.Module):
    def __init__(self, inChannels, outChannels, groups, stride):
        super().__init__()
        self.a = nn.Conv2d(inChannels, outChannels, kernel_size=1, bias=False)
        self.a_bn = nn.BatchNorm2d(outChannels)
        self.a_relu = nn.ReLU(inplace=True)
        self.b = nn.Conv2d(
            outChannels,
            outChannels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.b_bn = nn.BatchNorm2d(outChannels)
        self.b_relu = nn.ReLU(inplace=True)
        self.c = nn.Conv2d(outChannels, outChannels, kernel_size=1, bias=False)
        self.c_bn = nn.BatchNorm2d(outChannels)

    def forward(self, x):
        x = self.a_relu(self.a_bn(self.a(x)))
        x = self.b_relu(self.b_bn(self.b(x)))
        return self.c_bn(self.c(x))


class _RegNetXBottleneck(nn.Module):
    def __init__(self, inChannels, outChannels, stride, groupWidth=16):
        super().__init__()
        if outChannels % groupWidth:
            raise ValueError("RegNet-X stage widths must be divisible by the group width")
        self.proj_block = inChannels != outChannels or stride != 1
        if self.proj_block:
            self.proj = nn.Conv2d(
                inChannels, outChannels, kernel_size=1, stride=stride, bias=False
            )
            self.bn = nn.BatchNorm2d(outChannels)
        self.f = _RegNetXTransform(
            inChannels, outChannels, outChannels // groupWidth, stride
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.bn(self.proj(x)) if self.proj_block else x
        return self.relu(identity + self.f(x))


class _RegNetXStage(nn.Module):
    def __init__(self, inChannels, outChannels, depth, stride):
        super().__init__()
        for index in range(depth):
            self.add_module(
                f"b{index + 1}",
                _RegNetXBottleneck(
                    inChannels if index == 0 else outChannels,
                    outChannels,
                    stride if index == 0 else 1,
                ),
            )

    def forward(self, x):
        for block in self.children():
            x = block(x)
        return x


class _Cifar10RegNetX400MF(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential()
        self.stem.add_module("conv", nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False))
        self.stem.add_module("bn", nn.BatchNorm2d(32))
        self.stem.add_module("relu", nn.ReLU(inplace=True))
        self.s1 = _RegNetXStage(32, 32, depth=1, stride=1)
        self.s2 = _RegNetXStage(32, 64, depth=2, stride=2)
        self.s3 = _RegNetXStage(64, 160, depth=7, stride=2)
        self.s4 = _RegNetXStage(160, 384, depth=12, stride=2)
        self.head = nn.Module()
        self.head.add_module("avg_pool", nn.AdaptiveAvgPool2d((1, 1)))
        self.head.add_module("fc", nn.Linear(384, 10))

    def forward(self, x):
        x = self.stem(x)
        x = self.s1(x)
        x = self.s2(x)
        x = self.s3(x)
        x = self.s4(x)
        x = self.head.avg_pool(x)
        x = torch.flatten(x, 1)
        return self.head.fc(x)


def _loadVerifiedCheckpoint(spec, progressCallback=None):
    checkpointPath = os.path.join(DATA_PATH, spec["checkpoint"])
    expectedSha256 = str(spec.get("sha256", "")).upper()
    if not os.path.isfile(checkpointPath):
        if len(expectedSha256) != 64 or any(c not in "0123456789ABCDEF" for c in expectedSha256):
            raise ValueError("A valid SHA-256 checksum is required for a downloaded checkpoint")
        if not spec.get("checkpoint_url"):
            raise ValueError("A checkpoint URL is required for a downloaded checkpoint")
        os.makedirs(os.path.dirname(checkpointPath), exist_ok=True)
        try:
            if progressCallback:
                progressCallback(0.0, "Downloading model weights...")
            torch.hub.download_url_to_file(
                spec["checkpoint_url"], checkpointPath, hash_prefix=expectedSha256.lower(), progress=False
            )
            if progressCallback:
                progressCallback(1.0, "Extracting model weights...")
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"Failed to download pretrained checkpoint: {error}") from error
    actualSha256 = validationUtils._computeSha256(checkpointPath)
    if expectedSha256 and actualSha256 != expectedSha256:
        raise ValueError(
            "Checkpoint checksum mismatch. "
            f"Expected {expectedSha256}, got {actualSha256}."
        )

    try:
        checkpoint = torch.load(checkpointPath, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError("Failed to load pretrained checkpoint safely on CPU") from error
    return checkpoint, actualSha256


def _buildSmallResnet18(spec, _progressCallback=None):
    checkpoint, actualSha256 = _loadVerifiedCheckpoint(spec, _progressCallback)

    if not validationUtils._is_state_dict(checkpoint):
        raise ValueError("Checkpoint is not a valid tensor state dictionary")

    model = Cifar10ResNet([2, 2, 2, 2], numClasses=int(spec["num_classes"]))
    model.maxpool = nn.Identity()
    try:
        model.load_state_dict(checkpoint, strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint is incompatible with the small-image ResNet-18 architecture") from error
    return model, actualSha256


def _buildCifar10RegNetX400MF(spec, _progressCallback=None):
    checkpoint, actualSha256 = _loadVerifiedCheckpoint(spec, _progressCallback)
    stateDict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not validationUtils._is_state_dict(stateDict):
        raise ValueError("Checkpoint does not contain a valid tensor state dictionary")

    model = _Cifar10RegNetX400MF()
    try:
        model.load_state_dict(stateDict, strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint is incompatible with the CIFAR-10 RegNet-X-400MF architecture") from error
    return model, actualSha256


def _buildTorchvisionModel(spec, _progressCallback=None):
    if _progressCallback:
        _progressCallback(0.0, "Downloading model weights...")
    architecture, weights = featuresUtils._resolveTorchvisionWeights(spec)
    try:
        stateDict = weights.get_state_dict(
            model_dir=os.path.join(DATA_PATH, "pretrained_models", "torchvision"),
            map_location="cpu",
            check_hash=True,
            weights_only=True,
            progress=False,
        )
        if _progressCallback:
            _progressCallback(0.5, "Loading model architecture...")
        model = tvModels.get_model(architecture, weights=None, num_classes=int(spec["num_classes"]))
        if _progressCallback:
            _progressCallback(0.75, "Applying model weights...")
        model.load_state_dict(stateDict, strict=True)
        if _progressCallback:
            _progressCallback(1.0, "Model ready...")
    except Exception as error:
        raise RuntimeError(
            f"Failed to load the pretrained {architecture} weights: {error}"
        ) from error
    return model, None


def _buildRobustBenchModel(spec, _progressCallback=None):
    try:
        from robustbench.utils import load_model
    except ImportError as error:
        raise RuntimeError(
            "RobustBench or one of its dependencies is not installed. Install the project requirements."
        ) from error

    try:
        if _progressCallback:
            _progressCallback(0.0, "Downloading RobustBench model...")
        model = load_model(
            model_name=spec["model_name"],
            dataset=spec["dataset"],
            threat_model=spec["threat_model"],
            model_dir=os.path.join(DATA_PATH, "pretrained_models", "robustbench"),
        )
        if _progressCallback:
            _progressCallback(1.0, "Model ready...")
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        raise RuntimeError(
            f"Failed to load RobustBench model {spec['model_name']} for {spec['dataset']}: {error}"
        ) from error
    return model, None


_MODEL_BUILDERS = {
    "small_resnet18_no_maxpool": _buildSmallResnet18,
    "cifar10_regnet_x_400mf": _buildCifar10RegNetX400MF,
    "torchvision": _buildTorchvisionModel,
    "robustbench": _buildRobustBenchModel,
}


@st.cache_resource(show_spinner=False)
def _loadModelCached(modelName, datasetName):
    spec = featuresUtils.getModelSpec(modelName, datasetName)
    builder = _MODEL_BUILDERS.get(spec["builder"])
    if builder is None:
        raise ValueError(f"Unknown model builder '{spec['builder']}' for {modelName} on {datasetName}")

    model, checkpointSha256 = builder(spec, None)
    model.eval()

    inputShape = tuple(int(value) for value in spec["input_shape"])
    numClasses = int(spec["num_classes"])
    with torch.no_grad():
        logits = model(torch.zeros(2, *inputShape))
    if logits.ndim != 2 or logits.shape[1] != numClasses:
        raise ValueError(
            f"Model forward-pass validation failed: expected output shape [batch, {numClasses}], "
            f"got {tuple(logits.shape)}"
        )

    return {
        "model": model,
        "checkpointSha256": checkpointSha256,
        "outputShape": tuple(logits.shape),
        "numClasses": numClasses,
        "inputShape": inputShape,
        "normalization": featuresUtils.getNormalization(spec),
    }


def loadModel(modelName, datasetName, _progressCallback=None):
    if _progressCallback:
        _progressCallback(0.0, f"Preparing {modelName}...")
    result = _loadModelCached(modelName, datasetName)
    if _progressCallback:
        _progressCallback(1.0, f"Loaded {modelName}...")
    return result
