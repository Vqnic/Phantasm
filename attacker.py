import torch
import numpy as np

import art.attacks.evasion
from art.estimators.classification import PyTorchClassifier
from cleverhans.torch.attacks.fast_gradient_method import fast_gradient_method
from cleverhans.torch.attacks.projected_gradient_descent import projected_gradient_descent
import foolbox as fb

import datasetUtils
import modelUtils


def tensorToNumpy(tensor):
    return tensor.detach().cpu().numpy()


def numpyToTensor(array, device="cpu"):
    return torch.from_numpy(array).to(device)


def _prepareModel(model, normalization, device):
    # Wrap the model so it accepts [0, 1] inputs, move it to the device and set eval mode.
    if normalization:
        model = modelUtils._NormalizedModel(model, normalization["mean"], normalization["std"])
    return model.to(device).eval()


def runAttack(model, dataLoader, attack, normalization=None, device="cpu"):
    # Run a single attack on all batches and return adversarial examples.
    model = _prepareModel(model, normalization, device)
    adversarialExamples = []
    
    for images, labels in dataLoader:
        images = images.to(device)
        labels = labels.to(device)
        
        try:
            if attack["attackLib"] == "CleverHans":
                advExamples = _runCleverHansAttack(model, images, labels, attack, device)
            elif attack["attackLib"] == "Foolbox":
                advExamples = _runFoolboxAttack(model, images, labels, attack, normalization, device)
            elif attack["attackLib"] == "ART":
                advExamples = _runArtAttack(model, images, labels, attack, normalization, device)
            else:
                raise ValueError(f"Unknown attack library: {attack['attackLib']}")
            
            adversarialExamples.append(advExamples)
        except Exception as e:
            raise RuntimeError(f"Batch processing failed: {str(e)}") from e
    
    return torch.cat(adversarialExamples, dim=0)


def _runCleverHansAttack(model, images, labels, attack, device):
    
    attackName = attack["attackName"]
    attackParams = attack.get("attackParams", {})
    
    # CleverHans expects a callable that returns logits
    def model_fn(x):
        return model(x)
    
    if attackName == "FGSM":
        epsilon = attackParams.get("epsilon", 0.03)
        adversarialExamples = fast_gradient_method(
            model_fn=model_fn,
            x=images,
            eps=epsilon,
            norm=np.inf,
            clip_min=0.0,
            clip_max=1.0,
        )
    elif attackName == "PGD":
        epsilon = attackParams.get("epsilon", 0.03)
        stepSize = attackParams.get("stepSize", 0.01)
        iterations = attackParams.get("iterations", 40)
        
        adversarialExamples = projected_gradient_descent(
            model_fn=model_fn,
            x=images,
            eps=epsilon,
            eps_iter=stepSize,
            nb_iter=iterations,
            norm=np.inf,
            clip_min=0.0,
            clip_max=1.0,
            rand_init=True,
        )
    else:
        raise ValueError(f"Unknown CleverHans attack: {attackName}")
    
    return adversarialExamples


def _runFoolboxAttack(model, images, labels, attack, normalization=None, device="cpu"):
    attackName = attack["attackName"]
    attackParams = attack.get("attackParams", {})
    epsilon = attackParams.get("epsilon", 0.03)
    
    fbModel = fb.PyTorchModel(model, bounds=(0, 1), device=device)
    
    if attackName == "FGSM":
        fbAttack = fb.attacks.FGSM()
        adversarialExamples, _, _ = fbAttack(fbModel, images, labels, epsilons=epsilon)
    elif attackName == "PGD":
        iterations = attackParams.get("iterations", 40)
        fbAttack = fb.attacks.PGD(steps=iterations, random_start=True)
        adversarialExamples, _, _ = fbAttack(fbModel, images, labels, epsilons=epsilon)
    else:
        raise ValueError(f"Unknown Foolbox attack: {attackName}")
    
    return adversarialExamples


def _runArtAttack(model, images, labels, attack, normalization=None, device="cpu"):
    attackName = attack["attackName"]
    attackParams = attack.get("attackParams", {})
    
    imagesNumpy = tensorToNumpy(images)
    labelsNumpy = tensorToNumpy(labels)
    
    inputShape = tuple(images.shape[1:])
    nbClasses = 10
    
    artModel = PyTorchClassifier(
        model=model,
        loss=torch.nn.CrossEntropyLoss(),
        optimizer=None,
        input_shape=inputShape,
        nb_classes=nbClasses,
        device_type="gpu" if device == "cuda" else "cpu",
    )
    
    if attackName == "FGSM":
        epsilon = attackParams.get("epsilon", 0.03)
        artAttack = art.attacks.evasion.FastGradientMethod(artModel, eps=epsilon)
        adversarialNumpy = artAttack.generate(imagesNumpy)
    elif attackName == "PGD":
        epsilon = attackParams.get("epsilon", 0.03)
        stepSize = attackParams.get("stepSize", 0.01)
        iterations = attackParams.get("iterations", 40)
        artAttack = art.attacks.evasion.ProjectedGradientDescent(
            artModel,
            eps=epsilon,
            eps_step=stepSize,
            max_iter=iterations,
        )
        adversarialNumpy = artAttack.generate(imagesNumpy)
    else:
        raise ValueError(f"Unknown ART attack: {attackName}")
    
    adversarialExamples = numpyToTensor(adversarialNumpy, device)
    return adversarialExamples


def evaluateCleanAccuracy(model, dataLoader, normalization=None, device="cpu"):
    model = _prepareModel(model, normalization, device)
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataLoader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    return correct / total if total > 0 else 0.0


def evaluateRobustness(model, dataLoader, adversarialExamples, normalization=None, device="cpu"):
    model = _prepareModel(model, normalization, device)
    correct = 0
    total = 0
    advExampleIndex = 0
    
    with torch.no_grad():
        for _, labels in dataLoader:
            labels = labels.to(device)
            batchSize = labels.size(0)
            
            if advExampleIndex + batchSize <= len(adversarialExamples):
                advImages = adversarialExamples[advExampleIndex:advExampleIndex + batchSize].to(device)
                outputs = model(advImages)
                predicted = outputs.argmax(dim=1)
                correct += (predicted == labels).sum().item()
                total += batchSize
                advExampleIndex += batchSize
    
    return correct / total if total > 0 else 0.0


def evaluateAttackOutcome(model, dataLoader, adversarialExamples, normalization=None, device="cpu"):
    """
    Compare clean and adversarial predictions sample by sample.

    The attack success rate is the share of originally correct samples that
    the attack caused the model to misclassify, so it always lies in [0, 1].
    """
    model = _prepareModel(model, normalization, device)
    total = 0
    cleanCorrect = 0
    advCorrect = 0
    flipped = 0
    index = 0

    with torch.no_grad():
        for images, labels in dataLoader:
            batchSize = labels.size(0)
            if index + batchSize > len(adversarialExamples):
                break

            labels = labels.to(device)
            cleanRight = model(images.to(device)).argmax(dim=1) == labels
            advRight = model(adversarialExamples[index:index + batchSize].to(device)).argmax(dim=1) == labels

            total += batchSize
            cleanCorrect += cleanRight.sum().item()
            advCorrect += advRight.sum().item()
            flipped += (cleanRight & ~advRight).sum().item()
            index += batchSize

    return {
        "total": total,
        "cleanCorrect": cleanCorrect,
        "advCorrect": advCorrect,
        "flipped": flipped,
        "robustAccuracy": advCorrect / total if total else 0.0,
        "attackSuccess": flipped / cleanCorrect if cleanCorrect else 0.0,
    }


def collectRetainedImagePairs(
    model,
    dataLoader,
    adversarialExamples,
    datasetIndices,
    normalization=None,
    device="cpu",
    maxPairs=20,
):
    """
    Retain up to maxPairs image pairs in evaluation order.

    Priority:
    1) Samples where clean prediction is correct and adversarial prediction is wrong.
    2) Other evaluated samples, preserving order.
    """
    if maxPairs <= 0:
        return []

    model = _prepareModel(model, normalization, device)

    successfulPairs = []
    fallbackPairs = []
    index = 0

    if datasetIndices is None:
        datasetIndices = []

    with torch.no_grad():
        for images, labels in dataLoader:
            batchSize = labels.size(0)
            if index + batchSize > len(adversarialExamples):
                break

            imagesDevice = images.to(device)
            labelsDevice = labels.to(device)
            advBatch = adversarialExamples[index:index + batchSize].to(device)

            cleanPredictions = model(imagesDevice).argmax(dim=1)
            adversarialPredictions = model(advBatch).argmax(dim=1)

            for sampleOffset in range(batchSize):
                sampleIndex = index + sampleOffset
                datasetIndex = (
                    int(datasetIndices[sampleIndex])
                    if sampleIndex < len(datasetIndices)
                    else int(sampleIndex)
                )

                labelValue = int(labelsDevice[sampleOffset].item())
                cleanPredictionValue = int(cleanPredictions[sampleOffset].item())
                adversarialPredictionValue = int(adversarialPredictions[sampleOffset].item())
                attackSucceeded = bool(
                    cleanPredictionValue == labelValue
                    and adversarialPredictionValue != labelValue
                )

                pairRecord = {
                    "datasetIndex": datasetIndex,
                    "label": labelValue,
                    "cleanPrediction": cleanPredictionValue,
                    "adversarialPrediction": adversarialPredictionValue,
                    "attackSucceeded": attackSucceeded,
                    "originalImage": images[sampleOffset].detach().cpu().clamp(0.0, 1.0),
                    "adversarialImage": advBatch[sampleOffset].detach().cpu().clamp(0.0, 1.0),
                }

                if attackSucceeded:
                    successfulPairs.append(pairRecord)
                else:
                    fallbackPairs.append(pairRecord)

            index += batchSize

    retainedPairs = successfulPairs[:maxPairs]
    remainingSlots = maxPairs - len(retainedPairs)
    if remainingSlots > 0:
        retainedPairs.extend(fallbackPairs[:remainingSlots])

    return retainedPairs