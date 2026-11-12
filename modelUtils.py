import hashlib
import io
import os
import pickle
from collections.abc import Mapping

import streamlit as st
import torch
import torch.nn as nn

import validationUtils

PRETRAINED_MODEL_CONFIG_NAME = "pretrained_cifar10_resnet18"
PRETRAINED_MODEL_DISPLAY_NAME = "Pretrained CIFAR-10 ResNet-18"
PRETRAINED_MODEL_SHA256 = "72D30CA70E7D54E24A26628113604C40BC872EB8DC7A44F50EC58C3A1400F1B0"

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2471, 0.2435, 0.2616]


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


def buildCifar10Resnet18():
    return Cifar10ResNet([2, 2, 2, 2], numClasses=10)


@st.cache_resource(show_spinner=False)
def loadPretrainedCifar10Resnet18(checkpointPath, expectedSha256=PRETRAINED_MODEL_SHA256):
    if not isinstance(checkpointPath, str) or not checkpointPath.strip():
        raise ValueError("A valid checkpoint path is required")
    if not os.path.isfile(checkpointPath):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpointPath}")

    actualSha256 = validationUtils._computeSha256(checkpointPath)
    expectedSha256 = str(expectedSha256).upper()
    if actualSha256 != expectedSha256:
        raise ValueError(
            "Checkpoint checksum mismatch. "
            f"Expected {expectedSha256}, got {actualSha256}."
        )

    try:
        checkpoint = torch.load(checkpointPath, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError("Failed to load pretrained checkpoint safely on CPU") from error

    if not validationUtils._is_state_dict(checkpoint):
        raise ValueError("Checkpoint is not a valid tensor state dictionary")

    model = buildCifar10Resnet18()
    try:
        model.load_state_dict(checkpoint, strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint is incompatible with CIFAR-10 ResNet-18 architecture") from error

    model.eval()

    with torch.no_grad():
        logits = model(torch.zeros(4, 3, 32, 32))
    if logits.ndim != 2 or logits.shape[1] != 10:
        raise ValueError(
            "Model forward-pass validation failed: expected output shape [batch, 10]"
        )

    return {
        "model": model,
        "checkpointSha256": actualSha256,
        "outputShape": tuple(logits.shape),
        "numClasses": int(logits.shape[1]),
        "normalization": {
            "mean": CIFAR10_MEAN,
            "std": CIFAR10_STD,
        },
    }
