import torch
import numpy as np
import time

import art.attacks.evasion
from art.attacks.evasion import DeepFool
from art.estimators.classification import PyTorchClassifier
from cleverhans.torch.attacks.fast_gradient_method import fast_gradient_method
from cleverhans.torch.attacks.projected_gradient_descent import projected_gradient_descent
import foolbox as fb

import utils.datasetUtils as datasetUtils
import utils.modelUtils as modelUtils


def _prepareModel(model, normalization, device):
    # Wrap the model so it accepts [0, 1] inputs, move it to the device and set eval mode.
    if normalization:
        model = modelUtils._NormalizedModel(model, normalization["mean"], normalization["std"])
    return model.to(device).eval()


def _syncIfCuda(device):
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _addTiming(timingCollector, key, duration):
    if isinstance(timingCollector, dict):
        timingCollector[key] = float(timingCollector.get(key, 0.0)) + float(duration)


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
            y=labels,
            eps=epsilon,
            norm=np.inf,
            clip_min=0.0,
            clip_max=1.0,
        )
    elif attackName == "PGD":
        epsilon = attackParams.get("epsilon", 0.03)
        stepSize = attackParams.get("stepSize", 0.01)
        iterations = attackParams.get("iterations", 40)
        randomStart = bool(attackParams.get("randomStart", True))
        
        adversarialExamples = projected_gradient_descent(
            model_fn=model_fn,
            x=images,
            y=labels,
            eps=epsilon,
            eps_iter=stepSize,
            nb_iter=iterations,
            norm=np.inf,
            clip_min=0.0,
            clip_max=1.0,
            rand_init=randomStart,
        )
    elif attackName == "L2FGM":
        epsilon = attackParams.get("epsilon", 1.0)
        adversarialExamples = fast_gradient_method(
            model_fn=model_fn,
            x=images,
            y=labels,
            eps=epsilon,
            norm=2,
            clip_min=0.0,
            clip_max=1.0,
        )
    elif attackName == "L2PGD":
        epsilon = attackParams.get("epsilon", 1.0)
        stepSize = attackParams.get("stepSize", 0.1)
        iterations = attackParams.get("iterations", 20)
        randomStart = bool(attackParams.get("randomStart", True))

        adversarialExamples = projected_gradient_descent(
            model_fn=model_fn,
            x=images,
            y=labels,
            eps=epsilon,
            eps_iter=stepSize,
            nb_iter=iterations,
            norm=2,
            clip_min=0.0,
            clip_max=1.0,
            rand_init=randomStart,
        )
    elif attackName == "BIM":
        epsilon = attackParams.get("epsilon", 0.03)
        stepSize = attackParams.get("stepSize", 0.005)
        iterations = attackParams.get("iterations", 10)

        adversarialExamples = projected_gradient_descent(
            model_fn=model_fn,
            x=images,
            y=labels,
            eps=epsilon,
            eps_iter=stepSize,
            nb_iter=iterations,
            norm=np.inf,
            clip_min=0.0,
            clip_max=1.0,
            rand_init=False,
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
        stepSize = attackParams.get("stepSize", 0.01)
        iterations = attackParams.get("iterations", 40)
        randomStart = bool(attackParams.get("randomStart", True))
        linfPgdAttack = getattr(fb.attacks, "LinfProjectedGradientDescentAttack", None)
        if linfPgdAttack is None:
            linfPgdAttack = fb.attacks.LinfPGD
        fbAttack = linfPgdAttack(
            steps=iterations,
            abs_stepsize=stepSize,
            random_start=randomStart,
        )
        adversarialExamples, _, _ = fbAttack(fbModel, images, labels, epsilons=epsilon)
    elif attackName == "LinfDeepFool":
        steps = attackParams.get("steps", 50)
        candidates = attackParams.get("candidates", 10)
        overshoot = attackParams.get("overshoot", 0.02)
        fbAttack = fb.attacks.LinfDeepFoolAttack(
            steps=steps,
            candidates=candidates,
            overshoot=overshoot,
        )
        rawAdversarial, clippedAdversarial, _ = fbAttack(fbModel, images, labels, epsilons=epsilon)
        adversarialExamples = clippedAdversarial if clippedAdversarial is not None else rawAdversarial
    elif attackName == "L2PGD":
        stepSize = attackParams.get("stepSize", 0.01)
        iterations = attackParams.get("iterations", 40)
        randomStart = bool(attackParams.get("randomStart", True))
        fbAttack = fb.attacks.L2ProjectedGradientDescentAttack(
            abs_stepsize=stepSize,
            steps=iterations,
            random_start=randomStart,
        )
        rawAdversarial, clippedAdversarial, _ = fbAttack(fbModel, images, labels, epsilons=epsilon)
        adversarialExamples = clippedAdversarial if clippedAdversarial is not None else rawAdversarial
    elif attackName == "BoundaryAttack":
        steps = int(attackParams.get("steps", 50))
        sphericalStep = float(attackParams.get("sphericalStep", 0.01))
        sourceStep = float(attackParams.get("sourceStep", 0.01))
        sourceStepConvergence = float(attackParams.get("sourceStepConvergence", 1e-7))
        stepAdaptation = float(attackParams.get("stepAdaptation", 1.5))
        initDirections = int(attackParams.get("initDirections", 25))
        initSteps = int(attackParams.get("initSteps", 25))

        initAttack = fb.attacks.LinearSearchBlendedUniformNoiseAttack(
            directions=initDirections,
            steps=initSteps,
        )

        batchSize = int(images.shape[0])
        validInitMask = torch.zeros(batchSize, dtype=torch.bool, device=images.device)
        startingPoints = images.clone()

        batchInitException = None
        try:
            initRawAdversarial, initClippedAdversarial, initIsAdversarial = initAttack(
                fbModel,
                images,
                labels,
                epsilons=None,
            )
            batchStartingPoints = initClippedAdversarial if initClippedAdversarial is not None else initRawAdversarial
            if isinstance(batchStartingPoints, torch.Tensor) and batchStartingPoints.ndim >= 5 and batchStartingPoints.shape[0] == 1:
                batchStartingPoints = batchStartingPoints[0]
            if batchStartingPoints is None or not isinstance(batchStartingPoints, torch.Tensor):
                raise ValueError("BoundaryAttack initialization failed: no starting adversarial examples were produced.")
            if batchStartingPoints.shape != images.shape:
                raise ValueError("BoundaryAttack initialization returned unexpected starting-point tensor shape.")

            initSuccessTensor = torch.as_tensor(initIsAdversarial, device=images.device).reshape(-1).bool()
            if initSuccessTensor.numel() != batchSize:
                raise ValueError("BoundaryAttack initialization returned mismatched success-mask shape.")

            with torch.no_grad():
                startPredictions = model(batchStartingPoints).argmax(dim=1)
            genuinelyAdversarialMask = startPredictions.ne(labels)
            validInitMask = initSuccessTensor & genuinelyAdversarialMask
            startingPoints = batchStartingPoints
        except Exception as e:
            batchInitException = e
            for idx in range(batchSize):
                imageItem = images[idx : idx + 1]
                labelItem = labels[idx : idx + 1]
                try:
                    itemRawAdversarial, itemClippedAdversarial, itemIsAdversarial = initAttack(
                        fbModel,
                        imageItem,
                        labelItem,
                        epsilons=None,
                    )
                    itemStart = itemClippedAdversarial if itemClippedAdversarial is not None else itemRawAdversarial
                    if isinstance(itemStart, torch.Tensor) and itemStart.ndim >= 5 and itemStart.shape[0] == 1:
                        itemStart = itemStart[0]
                    if itemStart is None or not isinstance(itemStart, torch.Tensor):
                        continue
                    if itemStart.ndim == imageItem.ndim - 1:
                        itemStart = itemStart.unsqueeze(0)
                    if itemStart.shape != imageItem.shape:
                        continue

                    initSucceeded = bool(torch.as_tensor(itemIsAdversarial).reshape(-1).bool().any().item())
                    with torch.no_grad():
                        itemPrediction = model(itemStart).argmax(dim=1)
                    isGenuineAdversarial = bool(itemPrediction.ne(labelItem).item())
                    if initSucceeded and isGenuineAdversarial:
                        validInitMask[idx] = True
                        startingPoints[idx : idx + 1] = itemStart
                except Exception:
                    continue

        initFailureCount = int((~validInitMask).sum().item())
        if initFailureCount > 0:
            if batchInitException is not None:
                print(
                    f"BoundaryAttack batch initialization fallback triggered: {batchInitException}. "
                    f"Initialization failed for {initFailureCount}/{batchSize} samples in this batch; "
                    "failed samples were kept unchanged."
                )
            else:
                print(
                    f"BoundaryAttack initialization failed for {initFailureCount}/{batchSize} samples in this batch; "
                    "failed samples were kept unchanged."
                )

        fbAttack = fb.attacks.BoundaryAttack(
            init_attack=initAttack,
            steps=steps,
            spherical_step=sphericalStep,
            source_step=sourceStep,
            source_step_convergance=sourceStepConvergence,
            step_adaptation=stepAdaptation,
        )
        adversarialExamples = images.clone()
        if bool(validInitMask.any().item()):
            validIndices = validInitMask.nonzero(as_tuple=False).squeeze(1)
            validImages = images.index_select(0, validIndices)
            validLabels = labels.index_select(0, validIndices)
            validStartingPoints = startingPoints.index_select(0, validIndices)

            rawAdversarial, clippedAdversarial, _ = fbAttack(
                fbModel,
                validImages,
                validLabels,
                epsilons=epsilon,
                starting_points=validStartingPoints,
            )
            validAdversarial = clippedAdversarial if clippedAdversarial is not None else rawAdversarial
            if isinstance(validAdversarial, torch.Tensor) and validAdversarial.ndim >= 5 and validAdversarial.shape[0] == 1:
                validAdversarial = validAdversarial[0]
            adversarialExamples.index_copy_(0, validIndices, validAdversarial)
    else:
        raise ValueError(f"Unknown Foolbox attack: {attackName}")

    if isinstance(adversarialExamples, torch.Tensor) and adversarialExamples.ndim >= 5 and adversarialExamples.shape[0] == 1:
        adversarialExamples = adversarialExamples[0]
    
    return adversarialExamples


def _runArtAttack(model, images, labels, attack, normalization=None, device="cpu"):
    attackName = attack["attackName"]
    attackParams = attack.get("attackParams", {})
    
    imagesNumpy = images.detach().cpu().numpy()  #tensorToNumpy
    labelsNumpy = labels.detach().cpu().numpy().astype(np.int64, copy=False)  #tensorToNumpy
    
    inputShape = tuple(images.shape[1:])
    with torch.no_grad():
        nbClasses = int(model(images[:1].to(device)).shape[1])
    labelsOneHot = np.eye(nbClasses, dtype=np.float32)[labelsNumpy]
    
    artModel = PyTorchClassifier(
        model=model,
        loss=torch.nn.CrossEntropyLoss(),
        optimizer=None,
        input_shape=inputShape,
        nb_classes=nbClasses,
        clip_values=(0.0, 1.0),
        device_type="gpu" if device == "cuda" else "cpu",
    )
    
    if attackName == "FGSM":
        epsilon = attackParams.get("epsilon", 0.03)
        artAttack = art.attacks.evasion.FastGradientMethod(artModel, eps=epsilon)
        adversarialNumpy = artAttack.generate(imagesNumpy, y=labelsOneHot)
    elif attackName == "PGD":
        epsilon = attackParams.get("epsilon", 0.03)
        stepSize = attackParams.get("stepSize", 0.01)
        iterations = attackParams.get("iterations", 40)
        randomStart = bool(attackParams.get("randomStart", True))
        artAttack = art.attacks.evasion.ProjectedGradientDescent(
            artModel,
            norm=np.inf,
            eps=epsilon,
            eps_step=stepSize,
            max_iter=iterations,
            targeted=False,
            num_random_init=1 if randomStart else 0,
        )
        adversarialNumpy = artAttack.generate(imagesNumpy, y=labelsOneHot)
    elif attackName == "APGD":
        epsilon = attackParams.get("epsilon", 0.03)
        stepSize = attackParams.get("stepSize", 0.01)
        iterations = attackParams.get("iterations", 40)
        randomStart = bool(attackParams.get("randomStart", True))
        artAttack = art.attacks.evasion.AutoProjectedGradientDescent(
            artModel,
            norm=np.inf,
            eps=epsilon,
            eps_step=stepSize,
            max_iter=iterations,
            targeted=False,
            nb_random_init=1 if randomStart else 0,
            batch_size=int(images.shape[0]),
            verbose=False,
        )
        adversarialNumpy = artAttack.generate(imagesNumpy, y=labelsOneHot)
    elif attackName == "SquareAttack":
        epsilon = attackParams.get("epsilon", 0.03)
        maxIterations = attackParams.get("maxIterations", 100)
        pInit = attackParams.get("pInit", 0.8)
        restarts = attackParams.get("restarts", 1)
        artAttack = art.attacks.evasion.SquareAttack(
            artModel,
            norm=np.inf,
            eps=epsilon,
            max_iter=maxIterations,
            p_init=pInit,
            nb_restarts=restarts,
            batch_size=int(images.shape[0]),
            verbose=False,
        )
        adversarialNumpy = artAttack.generate(imagesNumpy, y=labelsOneHot)
    elif attackName == "CarliniL2":
        confidence = attackParams.get("confidence", 0.0)
        learningRate = attackParams.get("learningRate", 0.01)
        maxIterations = attackParams.get("maxIterations", 10)
        binarySearchSteps = attackParams.get("binarySearchSteps", 10)
        initialConst = attackParams.get("initialConst", 0.01)
        artAttack = art.attacks.evasion.CarliniL2Method(
            artModel,
            confidence=confidence,
            targeted=False,
            learning_rate=learningRate,
            binary_search_steps=binarySearchSteps,
            max_iter=maxIterations,
            initial_const=initialConst,
            batch_size=int(images.shape[0]),
            verbose=False,
        )
        adversarialNumpy = artAttack.generate(imagesNumpy, y=labelsOneHot)
    elif attackName == "DeepFool":
        maxIterations = attackParams.get("maxIterations", 100)
        epsilon = attackParams.get("epsilon", 1e-6)
        nbGrads = attackParams.get("nbGrads", 10)
        artAttack = DeepFool(
            artModel,
            max_iter=maxIterations,
            epsilon=epsilon,
            nb_grads=nbGrads,
        )
        adversarialNumpy = artAttack.generate(imagesNumpy, y=labelsOneHot)
    else:
        raise ValueError(f"Unknown ART attack: {attackName}")
    
    adversarialExamples = torch.from_numpy(adversarialNumpy).to(device)  #numpy to tensor
    return adversarialExamples


def evaluateCleanAccuracy(model, dataLoader, normalization=None, device="cpu", timingCollector=None):
    _syncIfCuda(device)
    modelPreparationStart = time.perf_counter()
    model = _prepareModel(model, normalization, device)
    _syncIfCuda(device)
    _addTiming(timingCollector, "modelPreparationSeconds", time.perf_counter() - modelPreparationStart)
    correct = 0
    total = 0
    dataIterator = iter(dataLoader)
    
    with torch.no_grad():
        while True:
            fetchStart = time.perf_counter()
            try:
                images, labels = next(dataIterator)
            except StopIteration:
                break
            _addTiming(timingCollector, "dataLoaderFetchSeconds", time.perf_counter() - fetchStart)

            batchPrepStart = time.perf_counter()
            images = images.to(device)
            labels = labels.to(device)
            _addTiming(timingCollector, "batchPreparationSeconds", time.perf_counter() - batchPrepStart)
            
            _syncIfCuda(device)
            cleanInferenceStart = time.perf_counter()
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            _syncIfCuda(device)
            _addTiming(
                timingCollector,
                "cleanModelInferenceSeconds",
                time.perf_counter() - cleanInferenceStart,
            )

            metricCalcStart = time.perf_counter()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            _addTiming(
                timingCollector,
                "accuracyMetricCalculationSeconds",
                time.perf_counter() - metricCalcStart,
            )
    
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


def evaluateAttackOutcome(model, dataLoader, adversarialExamples, normalization=None, device="cpu", timingCollector=None):
    """
    Compare clean and adversarial predictions sample by sample.

    The attack success rate is the share of originally correct samples that
    the attack caused the model to misclassify, so it always lies in [0, 1].
    """
    _syncIfCuda(device)
    modelPreparationStart = time.perf_counter()
    model = _prepareModel(model, normalization, device)
    _syncIfCuda(device)
    _addTiming(timingCollector, "modelPreparationSeconds", time.perf_counter() - modelPreparationStart)
    total = 0
    cleanCorrect = 0
    advCorrect = 0
    flipped = 0
    index = 0
    dataIterator = iter(dataLoader)

    with torch.no_grad():
        while True:
            fetchStart = time.perf_counter()
            try:
                images, labels = next(dataIterator)
            except StopIteration:
                break
            _addTiming(timingCollector, "dataLoaderFetchSeconds", time.perf_counter() - fetchStart)

            batchPrepStart = time.perf_counter()
            batchSize = labels.size(0)
            if index + batchSize > len(adversarialExamples):
                _addTiming(timingCollector, "batchPreparationSeconds", time.perf_counter() - batchPrepStart)
                break

            labels = labels.to(device)

            imagesDevice = images.to(device)
            adversarialBatch = adversarialExamples[index:index + batchSize].to(device)
            _addTiming(timingCollector, "batchPreparationSeconds", time.perf_counter() - batchPrepStart)

            _syncIfCuda(device)
            cleanInferenceStart = time.perf_counter()
            cleanPredicted = model(imagesDevice).argmax(dim=1)
            _syncIfCuda(device)
            _addTiming(
                timingCollector,
                "cleanModelInferenceSeconds",
                time.perf_counter() - cleanInferenceStart,
            )

            _syncIfCuda(device)
            adversarialInferenceStart = time.perf_counter()
            adversarialPredicted = model(adversarialBatch).argmax(dim=1)
            _syncIfCuda(device)
            _addTiming(
                timingCollector,
                "adversarialModelInferenceSeconds",
                time.perf_counter() - adversarialInferenceStart,
            )

            metricCalcStart = time.perf_counter()
            cleanRight = cleanPredicted == labels
            advRight = adversarialPredicted == labels

            total += batchSize
            cleanCorrect += cleanRight.sum().item()
            advCorrect += advRight.sum().item()
            flipped += (cleanRight & ~advRight).sum().item()
            index += batchSize
            _addTiming(
                timingCollector,
                "accuracyMetricCalculationSeconds",
                time.perf_counter() - metricCalcStart,
            )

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
    timingCollector=None,
):
    """
    Retain up to maxPairs image pairs in evaluation order.

    Priority:
    1) Samples where clean prediction is correct and adversarial prediction is wrong.
    2) Other evaluated samples, preserving order.
    """
    if maxPairs <= 0:
        return []

    _syncIfCuda(device)
    modelPreparationStart = time.perf_counter()
    model = _prepareModel(model, normalization, device)
    _syncIfCuda(device)
    _addTiming(timingCollector, "modelPreparationSeconds", time.perf_counter() - modelPreparationStart)

    successfulPairs = []
    fallbackPairs = []
    index = 0
    dataIterator = iter(dataLoader)

    if datasetIndices is None:
        datasetIndices = []

    with torch.no_grad():
        while True:
            fetchStart = time.perf_counter()
            try:
                images, labels = next(dataIterator)
            except StopIteration:
                break
            _addTiming(timingCollector, "dataLoaderFetchSeconds", time.perf_counter() - fetchStart)

            batchPrepStart = time.perf_counter()
            batchSize = labels.size(0)
            if index + batchSize > len(adversarialExamples):
                _addTiming(timingCollector, "batchPreparationSeconds", time.perf_counter() - batchPrepStart)
                break

            imagesDevice = images.to(device)
            labelsDevice = labels.to(device)
            advBatch = adversarialExamples[index:index + batchSize].to(device)
            _addTiming(timingCollector, "batchPreparationSeconds", time.perf_counter() - batchPrepStart)

            _syncIfCuda(device)
            cleanInferenceStart = time.perf_counter()
            cleanPredictions = model(imagesDevice).argmax(dim=1)
            _syncIfCuda(device)
            _addTiming(
                timingCollector,
                "cleanModelInferenceSeconds",
                time.perf_counter() - cleanInferenceStart,
            )

            _syncIfCuda(device)
            adversarialInferenceStart = time.perf_counter()
            adversarialPredictions = model(advBatch).argmax(dim=1)
            _syncIfCuda(device)
            _addTiming(
                timingCollector,
                "adversarialModelInferenceSeconds",
                time.perf_counter() - adversarialInferenceStart,
            )

            retentionProcessingStart = time.perf_counter()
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
            _addTiming(
                timingCollector,
                "imagePairRetentionProcessingSeconds",
                time.perf_counter() - retentionProcessingStart,
            )

            index += batchSize

    retainedPairs = successfulPairs[:maxPairs]
    remainingSlots = maxPairs - len(retainedPairs)
    if remainingSlots > 0:
        retainedPairs.extend(fallbackPairs[:remainingSlots])

    return retainedPairs


def collectRetainedImagePairsWithDiskStorage(
    model,
    dataLoader,
    adversarialExamples,
    datasetIndices,
    storageDir,
    normalization=None,
    device="cpu",
    timingCollector=None,
):
    """
    Retain ALL successful image pairs, saving them to disk instead of memory.
    Returns metadata with file paths instead of image tensors.
    
    Priority:
    1) Samples where clean prediction is correct and adversarial prediction is wrong.
    2) Other evaluated samples, preserving order.
    """
    import os
    from PIL import Image
    
    _syncIfCuda(device)
    modelPreparationStart = time.perf_counter()
    model = _prepareModel(model, normalization, device)
    _syncIfCuda(device)
    _addTiming(timingCollector, "modelPreparationSeconds", time.perf_counter() - modelPreparationStart)

    os.makedirs(storageDir, exist_ok=True)
    
    successfulPairs = []
    fallbackPairs = []
    index = 0
    dataIterator = iter(dataLoader)

    if datasetIndices is None:
        datasetIndices = []

    with torch.no_grad():
        while True:
            fetchStart = time.perf_counter()
            try:
                images, labels = next(dataIterator)
            except StopIteration:
                break
            _addTiming(timingCollector, "dataLoaderFetchSeconds", time.perf_counter() - fetchStart)

            batchPrepStart = time.perf_counter()
            batchSize = labels.size(0)
            if index + batchSize > len(adversarialExamples):
                _addTiming(timingCollector, "batchPreparationSeconds", time.perf_counter() - batchPrepStart)
                break

            imagesDevice = images.to(device)
            labelsDevice = labels.to(device)
            advBatch = adversarialExamples[index:index + batchSize].to(device)
            _addTiming(timingCollector, "batchPreparationSeconds", time.perf_counter() - batchPrepStart)

            _syncIfCuda(device)
            cleanInferenceStart = time.perf_counter()
            cleanPredictions = model(imagesDevice).argmax(dim=1)
            _syncIfCuda(device)
            _addTiming(
                timingCollector,
                "cleanModelInferenceSeconds",
                time.perf_counter() - cleanInferenceStart,
            )

            _syncIfCuda(device)
            adversarialInferenceStart = time.perf_counter()
            adversarialPredictions = model(advBatch).argmax(dim=1)
            _syncIfCuda(device)
            _addTiming(
                timingCollector,
                "adversarialModelInferenceSeconds",
                time.perf_counter() - adversarialInferenceStart,
            )

            retentionProcessingStart = time.perf_counter()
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

                # Save images to disk
                sampleId = f"{index + sampleOffset:06d}"
                originalImagePath = os.path.join(storageDir, f"{sampleId}_original.png")
                adversarialImagePath = os.path.join(storageDir, f"{sampleId}_adversarial.png")
                
                try:
                    # Save original image
                    origArray = images[sampleOffset].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                    origUint8 = (origArray * 255.0).round().clip(0, 255).astype("uint8")
                    origImage = Image.fromarray(origUint8)
                    origImage.save(originalImagePath)
                    
                    # Save adversarial image
                    advArray = advBatch[sampleOffset].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                    advUint8 = (advArray * 255.0).round().clip(0, 255).astype("uint8")
                    advImage = Image.fromarray(advUint8)
                    advImage.save(adversarialImagePath)
                except Exception as e:
                    print(f"Error saving images for sample {sampleId}: {e}")
                    continue

                pairRecord = {
                    "datasetIndex": datasetIndex,
                    "label": labelValue,
                    "cleanPrediction": cleanPredictionValue,
                    "adversarialPrediction": adversarialPredictionValue,
                    "attackSucceeded": attackSucceeded,
                    "originalImagePath": originalImagePath,
                    "adversarialImagePath": adversarialImagePath,
                }

                if attackSucceeded:
                    successfulPairs.append(pairRecord)
                else:
                    fallbackPairs.append(pairRecord)
            _addTiming(
                timingCollector,
                "imagePairRetentionProcessingSeconds",
                time.perf_counter() - retentionProcessingStart,
            )

            index += batchSize

    # Keep all successful pairs, then add fallback pairs if there are any
    retainedPairs = successfulPairs
    if len(fallbackPairs) > 0:
        retainedPairs.extend(fallbackPairs)

    return retainedPairs