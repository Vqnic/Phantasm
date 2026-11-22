import hashlib
import io
import json
import os
import shutil
import time
import zipfile

import numpy as np
import streamlit as st

import torch
import plotly.graph_objects as go
from PIL import Image
from torch.utils.data import DataLoader, Subset

import attacker
import configManager
from utils import datasetUtils
from utils import featuresUtils
from utils import modelUtils
from utils import graphUtils

st.set_page_config(layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        min-width: 420px;
        width: 420px;
    }
    [data-testid="stSidebar"] .stButton > button {
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "configManager" not in st.session_state:
    st.session_state.configManager = configManager.ConfigManager()

attackConfig = st.session_state.configManager


def formatAttackParamLabel(paramName):
    knownLabels = {
        "epsilon": "Epsilon",
        "stepSize": "Step Size",
        "iterations": "Iterations",
        "randomStart": "Random Start",
        "maxIterations": "Max Iterations",
        "learningRate": "Learning Rate",
        "confidence": "Confidence",
        "nbGrads": "Number of Gradients",
    }
    if paramName in knownLabels:
        return knownLabels[paramName]

    readableName = ""
    for index, char in enumerate(paramName.replace("_", " ")):
        if index > 0 and char.isupper() and readableName and readableName[-1].islower():
            readableName += " "
        readableName += char
    return readableName.strip().title() if readableName.strip() else str(paramName)


def createAttackSignature(attackInfo):
    signaturePayload = {
        "attackLib": attackInfo.get("attackLib"),
        "attackName": attackInfo.get("attackName"),
        "attackParams": attackInfo.get("attackParams", {}),
        "displayName": attackInfo.get("displayName"),
    }
    payloadText = json.dumps(signaturePayload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payloadText.encode("utf-8")).hexdigest()


def createDatasetIndicesSignature(datasetIndices):
    if not isinstance(datasetIndices, list):
        return ""
    payloadText = json.dumps(datasetIndices, separators=(",", ":"))
    return hashlib.sha256(payloadText.encode("utf-8")).hexdigest()


def getCurrentEvaluationContext():
    datasetIndices = st.session_state.get("loadedDatasetIndices", [])
    return {
        "projectName": attackConfig.projectName,
        "model": attackConfig.config.get("model"),
        "datasetName": st.session_state.get("loadedDatasetName"),
        "testSizeOption": st.session_state.get("loadedTestSizeOption"),
        "dataLoaderNumWorkers": st.session_state.get("loadedDatasetNumWorkers"),
        "datasetCount": st.session_state.get("loadedDatasetCount", 0),
        "datasetIndicesSignature": createDatasetIndicesSignature(datasetIndices),
    }


def clearEvaluationArtifacts():
    st.session_state.pop("attackResults", None)
    st.session_state.pop("retainedAttackImages", None)
    # Clean up disk storage for attack images
    cleanupAttackImages()


def findAttackResultById(attackResults, attackID):
    attacks = attackResults.get("attacks", []) if isinstance(attackResults, dict) else []
    for result in attacks:
        if result.get("attackID") == attackID:
            return result
    return None


def getAttackReviewAvailability(attackInfo):
    attackResults = st.session_state.get("attackResults")
    if not isinstance(attackResults, dict):
        return False, None, "Run attacks first."

    currentContext = getCurrentEvaluationContext()
    resultContext = attackResults.get("evaluationContext", {})
    if resultContext != currentContext:
        return False, None, "Results are stale for the current project."

    attackID = attackInfo.get("attackID")
    resultEntry = findAttackResultById(attackResults, attackID)
    if resultEntry is None:
        return False, None, "This attack has not completed in the latest run."

    expectedSignature = createAttackSignature(attackInfo)
    if resultEntry.get("attackSignature") != expectedSignature:
        return False, None, "This attack configuration changed. Run attacks again."

    if resultEntry.get("total", 0) <= 0:
        return False, None, "This attack did not complete successfully."

    retainedImages = st.session_state.get("retainedAttackImages")
    if not isinstance(retainedImages, dict):
        return False, resultEntry, "No reviewable images are available for this attack yet."

    retainedContext = retainedImages.get("evaluationContext", {})
    if retainedContext != currentContext:
        return False, resultEntry, "Retained image pairs are stale. Run attacks again."

    retainedByAttack = retainedImages.get("byAttackID", {})
    retainedForAttack = retainedByAttack.get(str(attackID)) if isinstance(retainedByAttack, dict) else None
    if not isinstance(retainedForAttack, dict):
        return False, resultEntry, "No reviewable images are available for this attack yet."

    if retainedForAttack.get("attackSignature") != expectedSignature:
        return False, resultEntry, "This attack configuration changed. Run attacks again."

    retainedPairs = retainedForAttack.get("pairs", [])
    if not isinstance(retainedPairs, list) or len(retainedPairs) == 0:
        return False, resultEntry, "No reviewable images are available for this attack yet."

    return True, retainedForAttack, None


def getAttackImageStorageDir():
    """Get the base directory for storing attack images."""
    projectName = attackConfig.projectName
    baseDir = os.path.join(os.getcwd(), "temp", "attack_images", projectName)
    return baseDir


def getAttackImageDir(attackID):
    """Get the directory for a specific attack's images."""
    baseDir = getAttackImageStorageDir()
    attackDir = os.path.join(baseDir, str(attackID))
    return attackDir


def initializeAttackImageDir(attackID):
    """Create the directory for storing attack images."""
    attackDir = getAttackImageDir(attackID)
    os.makedirs(attackDir, exist_ok=True)
    return attackDir


def saveTensorAsPng(tensor, filePath):
    """Save a tensor as a PNG file and return the file path."""
    try:
        imageArray = tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        imageUint8 = (imageArray * 255.0).round().clip(0, 255).astype("uint8")
        image = Image.fromarray(imageUint8)
        image.save(filePath)
        return filePath
    except Exception as e:
        print(f"Error saving PNG: {e}")
        return None


def loadPngAsTensor(filePath):
    """Load a PNG file as a tensor."""
    try:
        image = Image.open(filePath)
        imageArray = np.array(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(imageArray).permute(2, 0, 1)
        return tensor
    except Exception as e:
        print(f"Error loading PNG: {e}")
        return None


def cleanupAttackImages(attackID=None):
    """Clean up stored attack images. If attackID is None, clean all."""
    baseDir = getAttackImageStorageDir()
    if attackID is None:
        # Clean all images for the project
        if os.path.exists(baseDir):
            try:
                shutil.rmtree(baseDir)
            except Exception as e:
                print(f"Error cleaning up attack images: {e}")
    else:
        # Clean images for a specific attack
        attackDir = getAttackImageDir(attackID)
        if os.path.exists(attackDir):
            try:
                shutil.rmtree(attackDir)
            except Exception as e:
                print(f"Error cleaning up attack images for {attackID}: {e}")



def generateAttackImagesZip(attackInfo, reviewData):
    """Generate a ZIP file containing all retained images for an attack."""
    if not isinstance(reviewData, dict):
        return None
    
    retainedPairs = reviewData.get("pairs", [])
    if not isinstance(retainedPairs, list) or len(retainedPairs) == 0:
        return None
    
    datasetClassNames = st.session_state.get("loadedDatasetClassNames") or []
    
    def sanitizeFileComponent(value):
        text = str(value)
        allowed = []
        for char in text:
            if char.isalnum() or char in ("-", "_"):
                allowed.append(char)
            elif char in (" ", "."):
                allowed.append("_")
        sanitized = "".join(allowed).strip("_")
        return sanitized or "attack"
    
    def loadPngAsBytes(filePath):
        try:
            with open(filePath, "rb") as f:
                return f.read()
        except Exception:
            return None
    
    displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
    safeAttackName = sanitizeFileComponent(attackInfo.get("attackName", "attack"))
    safeDisplayName = sanitizeFileComponent(displayName)
    
    zipBuffer = io.BytesIO()
    imageCount = 0
    
    with zipfile.ZipFile(zipBuffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zipFile:
        # Create a summary file with metadata
        summaryLines = [
            f"Attack Export Summary",
            f"=====================",
            f"",
            f"Display Name: {displayName}",
            f"Library: {attackInfo.get('attackLib', '')}",
            f"Attack Name: {attackInfo.get('attackName', '')}",
            f"Attack ID: {attackInfo.get('attackID', '')}",
            f"",
            f"Parameters:",
        ]
        
        attackParams = attackInfo.get("attackParams", {})
        if isinstance(attackParams, dict) and attackParams:
            for paramKey, paramValue in attackParams.items():
                summaryLines.append(f"  {paramKey}: {paramValue}")
        else:
            summaryLines.append("  None")
        
        summaryLines.extend([
            f"",
            f"Total Image Pairs: {len(retainedPairs)}",
            f"",
            f"Images:",
        ])
        
        # Add all image pairs
        for sampleIndex, pair in enumerate(retainedPairs):
            originalImagePath = pair.get("originalImagePath")
            adversarialImagePath = pair.get("adversarialImagePath")
            
            # Try disk-based paths first, fall back to in-memory tensors
            if originalImagePath and adversarialImagePath:
                originalPngBytes = loadPngAsBytes(originalImagePath)
                adversarialPngBytes = loadPngAsBytes(adversarialImagePath)
            else:
                # Backward compatibility: load from in-memory tensors
                originalImage = pair.get("originalImage")
                adversarialImage = pair.get("adversarialImage")
                
                if isinstance(originalImage, torch.Tensor) and isinstance(adversarialImage, torch.Tensor):
                    try:
                        origArray = originalImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                        origUint8 = (origArray * 255.0).round().clip(0, 255).astype("uint8")
                        origImage = Image.fromarray(origUint8)
                        origBuffer = io.BytesIO()
                        origImage.save(origBuffer, format="PNG")
                        originalPngBytes = origBuffer.getvalue()
                        
                        advArray = adversarialImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                        advUint8 = (advArray * 255.0).round().clip(0, 255).astype("uint8")
                        advImage = Image.fromarray(advUint8)
                        advBuffer = io.BytesIO()
                        advImage.save(advBuffer, format="PNG")
                        adversarialPngBytes = advBuffer.getvalue()
                    except Exception:
                        continue
                else:
                    continue
            
            if originalPngBytes is None or adversarialPngBytes is None:
                continue
            
            groundTruth = int(pair.get("label", -1))
            cleanPrediction = int(pair.get("cleanPrediction", -1))
            adversarialPrediction = int(pair.get("adversarialPrediction", -1))
            datasetIndex = pair.get("datasetIndex", "?")
            attackSucceeded = bool(pair.get("attackSucceeded"))
            
            def className(classIndex):
                if 0 <= classIndex < len(datasetClassNames):
                    return datasetClassNames[classIndex]
                return f"Unknown ({classIndex})"
            
            safeDatasetIndex = sanitizeFileComponent(datasetIndex)
            fileStem = f"sample_{sampleIndex+1:04d}_idx{safeDatasetIndex}"
            
            # Add images
            zipFile.writestr(f"images/{fileStem}_original.png", originalPngBytes)
            zipFile.writestr(f"images/{fileStem}_adversarial.png", adversarialPngBytes)
            
            # Add metadata for this pair
            pairMetadata = {
                "sampleIndex": sampleIndex + 1,
                "datasetIndex": datasetIndex,
                "groundTruth": {
                    "index": groundTruth,
                    "name": className(groundTruth),
                },
                "cleanPrediction": {
                    "index": cleanPrediction,
                    "name": className(cleanPrediction),
                },
                "adversarialPrediction": {
                    "index": adversarialPrediction,
                    "name": className(adversarialPrediction),
                },
                "attackSucceeded": attackSucceeded,
            }
            zipFile.writestr(f"metadata/{fileStem}_metadata.json", json.dumps(pairMetadata, indent=2))
            
            # Update summary
            summaryLines.append(
                f"  {sampleIndex+1}. Dataset #{datasetIndex} - {'Success' if attackSucceeded else 'Not successful'}"
            )
            imageCount += 1
        
        # Write summary to ZIP
        zipFile.writestr("SUMMARY.txt", "\n".join(summaryLines))
    
    if imageCount == 0:
        return None
    
    zipBuffer.seek(0)
    return zipBuffer.getvalue()


def createSelectedTestLoader(fullDataset, referenceLoader, testSizeOption):
    if testSizeOption == "Quick Test - 100 images":
        selectedIndices = list(range(min(100, len(fullDataset))))
        selectedDataset = Subset(fullDataset, selectedIndices)
        selectedLoader = DataLoader(
            selectedDataset,
            batch_size=referenceLoader.batch_size,
            num_workers=referenceLoader.num_workers,
            shuffle=False,
        )
    else:
        selectedIndices = list(range(len(fullDataset)))
        selectedLoader = referenceLoader

    return selectedLoader, selectedIndices


def runAttacksAndGenerateResults(status_placeholder):
    # Run all configured attacks and evaluate model robustness.
    dataLoader = st.session_state.get("loadedDataLoader")
    attacks = attackConfig.getAttacks()
    model = st.session_state.get("loadedModel")
    normalization = st.session_state.get("modelNormalization")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    useCudaTiming = device == "cuda" and torch.cuda.is_available()
    buttonClickStartTime = st.session_state.pop("attackRunStartPerf", None)
    if useCudaTiming:
        torch.cuda.synchronize()
    evaluationStartTime = time.perf_counter()
    
    if not attacks:
        st.toast("No attacks configured. Add attacks before running.", icon="⚠️")
        return

    clearEvaluationArtifacts()
    
    evaluationContext = getCurrentEvaluationContext()
    results = {
        "cleanAccuracy": 0,
        "attacks": [],
        "evaluationContext": evaluationContext,
        "attackTimings": {},
    }
    stageTimings = {
        "cleanModelInferenceSeconds": 0.0,
        "adversarialModelInferenceSeconds": 0.0,
        "accuracyMetricCalculationSeconds": 0.0,
        "imagePairRetentionProcessingSeconds": 0.0,
        "batchPreparationSeconds": 0.0,
        "dataLoaderFetchSeconds": 0.0,
        "modelPreparationSeconds": 0.0,
        "evaluationOrchestrationSeconds": 0.0,
    }
    internalStageKeys = [
        "cleanModelInferenceSeconds",
        "adversarialModelInferenceSeconds",
        "accuracyMetricCalculationSeconds",
        "imagePairRetentionProcessingSeconds",
        "batchPreparationSeconds",
        "dataLoaderFetchSeconds",
        "modelPreparationSeconds",
    ]
    functionWallClockDiagnostics = {
        "evaluateCleanAccuracy": {
            "functionName": "evaluateCleanAccuracy",
            "callCount": 0,
            "totalFunctionSeconds": 0.0,
            "internallyMeasuredSeconds": 0.0,
        },
        "evaluateAttackOutcome": {
            "functionName": "evaluateAttackOutcome",
            "callCount": 0,
            "totalFunctionSeconds": 0.0,
            "internallyMeasuredSeconds": 0.0,
        },
        "collectRetainedImagePairs": {
            "functionName": "collectRetainedImagePairs",
            "callCount": 0,
            "totalFunctionSeconds": 0.0,
            "internallyMeasuredSeconds": 0.0,
        },
    }

    def snapshotInternalStageTimings():
        return {key: float(stageTimings.get(key, 0.0)) for key in internalStageKeys}

    def calculateInternalStageDeltaSeconds(beforeSnapshot, afterSnapshot):
        return sum(float(afterSnapshot.get(key, 0.0)) - float(beforeSnapshot.get(key, 0.0)) for key in internalStageKeys)

    totalAttackGenerationSeconds = 0.0
    retainedImageCollections = {
        "evaluationContext": evaluationContext,
        "byAttackID": {},
    }
    datasetIndices = st.session_state.get("loadedDatasetIndices", [])
    
    try:
        with status_placeholder.container():
            with st.status("Running attacks...", expanded=False) as status:
                # Evaluate clean accuracy
                orchestrationStart = time.perf_counter()
                st.write("Evaluating clean accuracy...")
                stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart

                cleanBeforeSnapshot = snapshotInternalStageTimings()
                if useCudaTiming:
                    torch.cuda.synchronize()
                cleanFunctionStart = time.perf_counter()
                cleanAccuracy = attacker.evaluateCleanAccuracy(
                    model,
                    dataLoader,
                    normalization,
                    device,
                    timingCollector=stageTimings,
                )
                if useCudaTiming:
                    torch.cuda.synchronize()
                cleanFunctionElapsed = time.perf_counter() - cleanFunctionStart
                cleanAfterSnapshot = snapshotInternalStageTimings()
                cleanInternalDelta = calculateInternalStageDeltaSeconds(cleanBeforeSnapshot, cleanAfterSnapshot)
                functionWallClockDiagnostics["evaluateCleanAccuracy"]["callCount"] += 1
                functionWallClockDiagnostics["evaluateCleanAccuracy"]["totalFunctionSeconds"] += cleanFunctionElapsed
                functionWallClockDiagnostics["evaluateCleanAccuracy"]["internallyMeasuredSeconds"] += cleanInternalDelta

                orchestrationStart = time.perf_counter()
                results["cleanAccuracy"] = cleanAccuracy
                st.write(f"✓ Clean accuracy: {cleanAccuracy:.2%}")
                stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart
                
                # Run each attack
                for index, attack in enumerate(attacks):
                    orchestrationStart = time.perf_counter()
                    attack_label = f"{attack['attackLib']} {attack['attackName']}"
                    st.write(f"Running {attack_label}...")
                    timingKey = str(attack["attackID"])
                    stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart

                    if useCudaTiming:
                        torch.cuda.synchronize()
                    attackStartTime = time.perf_counter()
                    
                    try:
                        advExamples = attacker.runAttack(model, dataLoader, attack, normalization, device)
                        if useCudaTiming:
                            torch.cuda.synchronize()
                        elapsedSeconds = time.perf_counter() - attackStartTime
                        totalAttackGenerationSeconds += elapsedSeconds

                        outcomeBeforeSnapshot = snapshotInternalStageTimings()
                        if useCudaTiming:
                            torch.cuda.synchronize()
                        outcomeFunctionStart = time.perf_counter()
                        outcome = attacker.evaluateAttackOutcome(
                            model,
                            dataLoader,
                            advExamples,
                            normalization,
                            device,
                            timingCollector=stageTimings,
                        )
                        if useCudaTiming:
                            torch.cuda.synchronize()
                        outcomeFunctionElapsed = time.perf_counter() - outcomeFunctionStart
                        outcomeAfterSnapshot = snapshotInternalStageTimings()
                        outcomeInternalDelta = calculateInternalStageDeltaSeconds(outcomeBeforeSnapshot, outcomeAfterSnapshot)
                        functionWallClockDiagnostics["evaluateAttackOutcome"]["callCount"] += 1
                        functionWallClockDiagnostics["evaluateAttackOutcome"]["totalFunctionSeconds"] += outcomeFunctionElapsed
                        functionWallClockDiagnostics["evaluateAttackOutcome"]["internallyMeasuredSeconds"] += outcomeInternalDelta

                        retentionBeforeSnapshot = snapshotInternalStageTimings()
                        if useCudaTiming:
                            torch.cuda.synchronize()
                        retentionFunctionStart = time.perf_counter()
                        
                        # Initialize storage directory for this attack
                        attackImageDir = initializeAttackImageDir(attack["attackID"])
                        
                        # Use disk-based storage to retain ALL images
                        retainedPairs = attacker.collectRetainedImagePairsWithDiskStorage(
                            model,
                            dataLoader,
                            advExamples,
                            datasetIndices,
                            attackImageDir,
                            normalization,
                            device,
                            timingCollector=stageTimings,
                        )
                        if useCudaTiming:
                            torch.cuda.synchronize()
                        retentionFunctionElapsed = time.perf_counter() - retentionFunctionStart
                        retentionAfterSnapshot = snapshotInternalStageTimings()
                        retentionInternalDelta = calculateInternalStageDeltaSeconds(retentionBeforeSnapshot, retentionAfterSnapshot)
                        functionWallClockDiagnostics["collectRetainedImagePairs"]["callCount"] += 1
                        functionWallClockDiagnostics["collectRetainedImagePairs"]["totalFunctionSeconds"] += retentionFunctionElapsed
                        functionWallClockDiagnostics["collectRetainedImagePairs"]["internallyMeasuredSeconds"] += retentionInternalDelta

                        retainedImageCollections["byAttackID"][str(attack["attackID"])] = {
                            "attackID": attack["attackID"],
                            "attackSignature": createAttackSignature(attack),
                            "pairs": retainedPairs,
                            "retainedCount": len(retainedPairs),
                        }

                        orchestrationStart = time.perf_counter()
                        results["attacks"].append({
                            "attackID": attack["attackID"],
                            "attackSignature": createAttackSignature(attack),
                            "attackLib": attack["attackLib"],
                            "attackName": attack["attackName"],
                            "displayName": attack.get("displayName"),
                            "retainedPairCount": len(retainedPairs),
                            "reviewableImagesAvailable": len(retainedPairs) > 0,
                            **outcome,
                        })
                        results["attackTimings"][timingKey] = {
                            "attackID": attack["attackID"],
                            "attackLib": attack["attackLib"],
                            "attackName": attack["attackName"],
                            "displayName": attack.get("displayName"),
                            "status": "completed",
                            "executionTimeSeconds": elapsedSeconds,
                        }
                        st.write(f"✓ {attack_label} complete")
                        stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart
                    except Exception as error:
                        if useCudaTiming:
                            torch.cuda.synchronize()
                        elapsedSeconds = time.perf_counter() - attackStartTime
                        totalAttackGenerationSeconds += elapsedSeconds

                        orchestrationStart = time.perf_counter()
                        results["attackTimings"][timingKey] = {
                            "attackID": attack["attackID"],
                            "attackLib": attack["attackLib"],
                            "attackName": attack["attackName"],
                            "displayName": attack.get("displayName"),
                            "status": "failed",
                            "executionTimeSeconds": elapsedSeconds,
                            "errorMessage": str(error),
                        }
                        st.write(f"✗ {attack_label} failed: {str(error)}")
                        stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart
                
                orchestrationStart = time.perf_counter()
                status.update(label="Attacks complete!", state="complete")
                stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart

        if useCudaTiming:
            torch.cuda.synchronize()
        evaluationEndTime = time.perf_counter()
        evaluationComputeSeconds = evaluationEndTime - evaluationStartTime

        buttonToEvaluationLatencySeconds = None
        totalButtonToCompletionSeconds = None
        if isinstance(buttonClickStartTime, (int, float)):
            buttonToEvaluationLatencySeconds = evaluationStartTime - buttonClickStartTime
            totalButtonToCompletionSeconds = evaluationEndTime - buttonClickStartTime

        otherEvaluationSeconds = evaluationComputeSeconds - totalAttackGenerationSeconds
        detailedStageTimings = {
            "attackGenerationSeconds": totalAttackGenerationSeconds,
            "cleanModelInferenceSeconds": float(stageTimings.get("cleanModelInferenceSeconds", 0.0)),
            "adversarialModelInferenceSeconds": float(stageTimings.get("adversarialModelInferenceSeconds", 0.0)),
            "accuracyMetricCalculationSeconds": float(stageTimings.get("accuracyMetricCalculationSeconds", 0.0)),
            "imagePairRetentionProcessingSeconds": float(stageTimings.get("imagePairRetentionProcessingSeconds", 0.0)),
            "batchPreparationSeconds": float(stageTimings.get("batchPreparationSeconds", 0.0)),
            "dataLoaderFetchSeconds": float(stageTimings.get("dataLoaderFetchSeconds", 0.0)),
            "modelPreparationSeconds": float(stageTimings.get("modelPreparationSeconds", 0.0)),
            "evaluationOrchestrationSeconds": float(stageTimings.get("evaluationOrchestrationSeconds", 0.0)),
        }
        accountedStageSeconds = sum(detailedStageTimings.values())
        unaccountedEvaluationOverheadSeconds = evaluationComputeSeconds - accountedStageSeconds

        timingBoundaryResidualSeconds = None
        if (
            isinstance(totalButtonToCompletionSeconds, (int, float))
            and isinstance(buttonToEvaluationLatencySeconds, (int, float))
        ):
            timingBoundaryResidualSeconds = totalButtonToCompletionSeconds - (
                buttonToEvaluationLatencySeconds + evaluationComputeSeconds
            )

        stageAccountingResidualSeconds = evaluationComputeSeconds - (
            accountedStageSeconds + unaccountedEvaluationOverheadSeconds
        )

        functionDiagnosticRows = []
        for functionKey in [
            "evaluateCleanAccuracy",
            "evaluateAttackOutcome",
            "collectRetainedImagePairs",
        ]:
            info = functionWallClockDiagnostics.get(functionKey, {})
            totalFunctionSeconds = float(info.get("totalFunctionSeconds", 0.0))
            internallyMeasuredSeconds = float(info.get("internallyMeasuredSeconds", 0.0))
            functionDiagnosticRows.append(
                {
                    "functionName": info.get("functionName", functionKey),
                    "dataLoaderPassCount": int(info.get("callCount", 0)),
                    "totalFunctionSeconds": totalFunctionSeconds,
                    "internallyMeasuredSeconds": internallyMeasuredSeconds,
                    "unmeasuredInternalSeconds": totalFunctionSeconds - internallyMeasuredSeconds,
                }
            )

        functionTotalsCombinedSeconds = sum(row["totalFunctionSeconds"] for row in functionDiagnosticRows)
        outsideAttackAndHelperFunctionsSeconds = (
            evaluationComputeSeconds - (totalAttackGenerationSeconds + functionTotalsCombinedSeconds)
        )

        results["timingSummary"] = {
            "buttonToEvaluationLatencySeconds": buttonToEvaluationLatencySeconds,
            "evaluationComputeSeconds": evaluationComputeSeconds,
            "totalButtonToCompletionSeconds": totalButtonToCompletionSeconds,
            "totalEvaluationSeconds": totalButtonToCompletionSeconds,
            "dataLoaderNumWorkers": int(getattr(dataLoader, "num_workers", st.session_state.get("loadedDatasetNumWorkers", 0) or 0)),
            "attackGenerationSeconds": totalAttackGenerationSeconds,
            "otherEvaluationSeconds": otherEvaluationSeconds,
            "detailedStageTimings": detailedStageTimings,
            "accountedStageSeconds": accountedStageSeconds,
            "unaccountedEvaluationOverheadSeconds": unaccountedEvaluationOverheadSeconds,
            "timingBoundaryResidualSeconds": timingBoundaryResidualSeconds,
            "stageAccountingResidualSeconds": stageAccountingResidualSeconds,
            "functionWallClockDiagnostics": functionDiagnosticRows,
            "outsideAttackAndHelperFunctionsSeconds": outsideAttackAndHelperFunctionsSeconds,
            "completedAttackCount": sum(
                1 for info in results["attackTimings"].values() if info.get("status") == "completed"
            ),
            "failedAttackCount": sum(
                1 for info in results["attackTimings"].values() if info.get("status") == "failed"
            ),
        }
        
        st.session_state.attackResults = results
        st.session_state.retainedAttackImages = retainedImageCollections
        st.toast(f"✓ Completed {len(results['attacks'])} of {len(attacks)} attacks", icon="✅")
        st.rerun()
    
    except Exception as error:
        st.error(f"Error during attack execution: {str(error)}")


def buildDonutFigure(results):
    # One row of donuts: baseline (clean) plus one donut per attack.
    cleanAccuracy = results.get("cleanAccuracy", 0)
    attacks = results.get("attacks", [])
    
    if not attacks:
        return None
    
    # Use total samples from first attack to infer clean accuracy metrics
    total = attacks[0].get("total", 1)
    cleanCorrect = int(cleanAccuracy * total)
    
    panels = [("Baseline (Clean)", cleanCorrect, total)]
    panels += [
        (a.get("displayName", f"{a['attackLib']}<br>{a['attackName']}"), a["advCorrect"], a["total"]) for a in attacks
    ]

    num_donuts = len(panels)
    donut_width = max(0.08, 0.9 / num_donuts)
    gap = 0.01
    fig = go.Figure()
    annotations = []
    for index, (title, correct, total) in enumerate(panels):
        start = index * (donut_width + gap)
        fig.add_trace(
            go.Pie(
                labels=["Classified", "Misclassified"],
                values=[correct, total - correct],
                hole=0.65,
                marker=dict(colors=["#22c55e", "#ef4444"]),
                sort=False,
                domain=dict(x=[start, start + donut_width], y=[0.2, 0.8]),
                textinfo="percent",
                showlegend=index == 0,
                hovertemplate="<b>%{label}</b><br>%{value} samples (%{percent})<extra></extra>",
            )
        )
        annotations.append(
            dict(text=title, x=start + donut_width / 2, y=0.05, showarrow=False, font=dict(size=11), xanchor="center", yanchor="top")
        )
    fig.update_layout(
        annotations=annotations,
        margin=dict(t=15, b=50, l=0, r=15),
        height=280,
    )
    return fig


def addProjectDialog():
    with st.form("add_project_form", clear_on_submit=True):
        projectName = st.text_input("Project name")
        submitted = st.form_submit_button("Create Project")

    if submitted:
        try:
            attackConfig.addProject(projectName)
            attackConfig.selectProject(projectName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.pending_project = projectName
            st.rerun()


@st.dialog("Delete project?")
def confirmDeleteProject(projectName):
    st.warning(f"Delete **{projectName}** and all of its saved files? This cannot be undone.")
    confirm, cancel = st.columns(2)
    if confirm.button(":red[Delete project]", key="confirm_delete_project"):
        try:
            attackConfig.deleteProject(projectName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.pending_project = attackConfig.projectName
            st.rerun()
    if cancel.button("Cancel", key="cancel_delete_project"):
        st.rerun()


def reviewGeneratedImagesDialog(attackInfo, reviewData=None):
    retainedPairs = []
    if isinstance(reviewData, dict):
        retainedPairs = reviewData.get("pairs", [])

    if not isinstance(retainedPairs, list) or len(retainedPairs) == 0:
        st.info("No retained image pairs are available for this attack yet.")
        return

    datasetClassNames = st.session_state.get("loadedDatasetClassNames") or []

    # Create left and right columns for the entire review section
    col_left, col_right = st.columns([1, 2], gap="medium")
    
    with col_left:
        st.markdown("**Controls**")
        
        filterOption = st.selectbox(
            "Filter",
            options=["All retained images", "Successful attacks only"],
            key=f"review_filter_{attackInfo.get('attackID')}",
        )

        filteredPairs = retainedPairs
        if filterOption == "Successful attacks only":
            filteredPairs = [pair for pair in retainedPairs if pair.get("attackSucceeded")]

        if len(filteredPairs) == 0:
            st.info("No retained samples match the selected filter.")
            return

        sampleOptions = []
        for sampleIndex, pair in enumerate(filteredPairs):
            datasetIndex = pair.get("datasetIndex", "?")
            successText = "Success" if pair.get("attackSucceeded") else "Not successful"
            sampleOptions.append(f"Sample {sampleIndex + 1} - Dataset #{datasetIndex} ({successText})")

        selectedSampleLabel = st.selectbox(
            "Sample",
            options=sampleOptions,
            index=0,
            key=f"review_sample_{attackInfo.get('attackID')}",
        )
    
    # Now get the selected pair after the sample selector is in col_left
    selectedPair = filteredPairs[sampleOptions.index(selectedSampleLabel)]

    groundTruth = int(selectedPair.get("label", -1))
    cleanPrediction = int(selectedPair.get("cleanPrediction", -1))
    adversarialPrediction = int(selectedPair.get("adversarialPrediction", -1))
    datasetIndex = selectedPair.get("datasetIndex", "?")
    attackSucceeded = bool(selectedPair.get("attackSucceeded"))

    def className(classIndex):
        if 0 <= classIndex < len(datasetClassNames):
            return datasetClassNames[classIndex]
        return f"Unknown ({classIndex})"

    # Load images from disk
    originalImagePath = selectedPair.get("originalImagePath")
    adversarialImagePath = selectedPair.get("adversarialImagePath")
    
    if not originalImagePath or not adversarialImagePath:
        # Fallback for in-memory tensors (backward compatibility)
        originalImage = selectedPair.get("originalImage")
        adversarialImage = selectedPair.get("adversarialImage")
        if isinstance(originalImage, torch.Tensor) and isinstance(adversarialImage, torch.Tensor):
            originalImageToDisplay = originalImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            adversarialImageToDisplay = adversarialImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        else:
            st.info("Retained image files are unavailable for this sample.")
            return
    else:
        # Load from disk
        try:
            originalImageObj = Image.open(originalImagePath)
            adversarialImageObj = Image.open(adversarialImagePath)
            originalImageToDisplay = np.array(originalImageObj, dtype=np.float32) / 255.0
            adversarialImageToDisplay = np.array(adversarialImageObj, dtype=np.float32) / 255.0
        except Exception as e:
            st.error(f"Could not load images from disk: {e}")
            return

    # Right column: images and metrics
    with col_right:
        # Images side by side
        img_col1, img_col2 = st.columns(2, gap="small")
        
        with img_col1:
            st.image(originalImageToDisplay, use_container_width=True)
            st.caption(f"**Original Image From Dataset**")
            st.caption(f"Ground Truth: \n{className(groundTruth)}")
            cleanMatchColor = ":green" if cleanPrediction == groundTruth else ":red"
            st.caption(f"Clean Prediction {cleanMatchColor}[\n{className(cleanPrediction)}]")
        
        with img_col2:
            st.image(adversarialImageToDisplay, use_container_width=True)
            st.caption(f"**Image After Applying Attack**")
            advMatchColor = ":green" if adversarialPrediction == groundTruth else ":red"
            st.caption(f"Adversarial Prediction {advMatchColor}[\n{className(adversarialPrediction)}]")

    def sanitizeFileComponent(value):
        text = str(value)
        allowed = []
        for char in text:
            if char.isalnum() or char in ("-", "_"):
                allowed.append(char)
            elif char in (" ", "."):
                allowed.append("_")
        sanitized = "".join(allowed).strip("_")
        return sanitized or "attack"

    def loadPngAsBytes(filePath):
        try:
            with open(filePath, "rb") as f:
                return f.read()
        except Exception as e:
            print(f"Error loading PNG bytes: {e}")
            return None

    # Load image bytes for download
    originalPngBytes = loadPngAsBytes(originalImagePath) if originalImagePath else None
    adversarialPngBytes = loadPngAsBytes(adversarialImagePath) if adversarialImagePath else None
    
    if originalPngBytes is None or adversarialPngBytes is None:
        st.warning("Selected sample cannot be exported because image data is unavailable.")
        return

    metadata = {
        "projectName": attackConfig.projectName,
        "attackID": attackInfo.get("attackID"),
        "displayName": displayName,
        "attackLibrary": attackInfo.get("attackLib"),
        "attackType": attackInfo.get("attackName"),
        "attackParams": attackParams,
        "datasetIndex": datasetIndex,
        "groundTruthLabel": {
            "index": groundTruth,
            "name": className(groundTruth),
        },
        "cleanPrediction": {
            "index": cleanPrediction,
            "name": className(cleanPrediction),
        },
        "adversarialPrediction": {
            "index": adversarialPrediction,
            "name": className(adversarialPrediction),
        },
        "attackSucceeded": attackSucceeded,
    }

    safeAttackName = sanitizeFileComponent(attackInfo.get("attackName", "attack"))
    safeDisplayName = sanitizeFileComponent(displayName)
    safeDatasetIndex = sanitizeFileComponent(datasetIndex)
    fileStem = f"{safeDisplayName}_{safeAttackName}_idx{safeDatasetIndex}"

    zipBuffer = io.BytesIO()
    with zipfile.ZipFile(zipBuffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zipFile:
        zipFile.writestr(f"{fileStem}_original.png", originalPngBytes)
        zipFile.writestr(f"{fileStem}_adversarial.png", adversarialPngBytes)
        zipFile.writestr("metadata.json", json.dumps(metadata, indent=2))
    zipBytes = zipBuffer.getvalue()

    # Add download buttons to left column
    with col_left:
        st.markdown("**Downloads**")
        st.download_button(
            "Download Selected Pair",
            data=zipBytes,
            file_name=f"{fileStem}.zip",
            mime="application/zip",
            key=f"download_pair_{attackInfo.get('attackID')}_{datasetIndex}",
            use_container_width=True,
        )
        
        # Export all images button with caching
        cacheKey = f"export_all_zip_{attackInfo.get('attackID')}"
        if cacheKey not in st.session_state:
            allImagesZipBytes = generateAttackImagesZip(attackInfo, reviewData)
            st.session_state[cacheKey] = allImagesZipBytes
        else:
            allImagesZipBytes = st.session_state[cacheKey]
        
        if allImagesZipBytes is not None and len(allImagesZipBytes) > 0:
            safeDisplayName = sanitizeFileComponent(displayName)
            safeAttackName = sanitizeFileComponent(attackInfo.get("attackName", "attack"))
            fileName = f"{safeDisplayName}_{safeAttackName}_all_images.zip"
            
            st.download_button(
                "Download All Images",
                data=allImagesZipBytes,
                file_name=fileName,
                mime="application/zip",
                key=f"download_all_{attackInfo.get('attackID')}",
                use_container_width=True,
            )
        else:
            st.warning("Could not generate ZIP file.")


# Specify Attack UI (huge wip, I was just testing out the dialog)
@st.dialog("Add an attack!")
def addAttack():
    st.write(f"Enter attack info here")
    
    displayName = ""
    col1, col2 = st.columns(2)
    
    with col1:
        displayName = st.text_input(
            "Display Name",
            max_chars=15,
            placeholder="e.g., My Attack"
        )
    
    with col2:
        library = st.selectbox(
            "Attack Library",
            ("CleverHans", "Foolbox", "ART"),
            index=None,
            placeholder="Specify attack library"
        )

    libraryOptions = () # Specific options for the attack depending on what they selected. 
    match(library):
        case "CleverHans":
            libraryOptions = ("FGSM", "PGD") # Attacks offered by cleverhans
        #case "AutoAttack":
        #    libraryOptions = ("example attack", "example attack") # Attacks offered by autoattack
        case "Foolbox":
            libraryOptions = ("FGSM", "PGD") # Attacks offered by foolbox
        case "ART":
            libraryOptions = ("FGSM", "PGD", "DeepFool") # Attacks offered by ART

    attackName = None
    if library : # Only let them actually pick this out if they already specified the library
        attackName = st.selectbox(
            "Attack Name",
            libraryOptions,
            index=None,
            placeholder="Specify attack name"
        )

    attackParams = {}
    if attackName == "FGSM":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for FGSM."
        )
        attackParams["epsilon"] = float(epsilon)
    elif attackName == "PGD":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for PGD."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.4f",
            help="Step size used in each PGD iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=40,
            step=1,
            help="Number of PGD optimization steps."
        )
        randomStart = st.toggle(
            "Random Start",
            value=True,
            help="Start from a random point inside the epsilon ball. Turn off for deterministic results."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
            "randomStart": bool(randomStart),
        })
    elif attackName == "DeepFool":
        maxIterations = st.number_input(
            "Max Iterations",
            min_value=1,
            max_value=1000,
            value=100,
            step=1,
            help="Maximum number of iterations for DeepFool optimization."
        )
        epsilon = st.number_input(
            "Epsilon",
            min_value=1e-8,
            max_value=0.1,
            value=1e-6,
            step=1e-7,
            format="%.8f",
            help="Small value used for gradient computation."
        )
        nbGrads = st.number_input(
            "Number of Gradients",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            help="Number of class gradients to use for attack."
        )
        attackParams.update({
            "maxIterations": int(maxIterations),
            "epsilon": float(epsilon),
            "nbGrads": int(nbGrads),
        })

    if st.button("Submit") and library and attackName:
        # Validate displayName: alphanumeric only, max 15 chars
        if displayName and not displayName.replace(" ", "").isalnum():
            st.error("Display Name must contain only alphanumeric characters and spaces.")
        else:
            attackConfig.addAttack(library, attackName, attackParams, displayName if displayName else None)
            clearEvaluationArtifacts()
            st.rerun()

with st.sidebar:
    st.header("Adversarial Attack Configurator")
    st.text("A playground for testing adversarial attacks!")
    
    # Track if attacks are running (will be set to True when status box is visible)
    attacks_running = st.session_state.get("attacks_running", False)

    pendingProject = st.session_state.pop("pending_project", None)
    if pendingProject:
        st.session_state.selected_project = pendingProject

    projects = attackConfig.getProjects()
    st.divider()
    st.subheader("Project Management")
    with st.container(border=True):
        if projects:
            selectedProject = st.session_state.get("selected_project")
            if selectedProject not in projects:
                selectedProject = attackConfig.projectName or projects[0]
                st.session_state.selected_project = selectedProject

            selectedProject = st.selectbox("Project", projects, key="selected_project", disabled=attacks_running)
            if selectedProject != attackConfig.projectName:
                attackConfig.selectProject(selectedProject)
                clearEvaluationArtifacts()
        else:
            st.info("Add a project to start configuring attacks.")

        if st.button("Create Project", key="open_add_project", use_container_width=True, disabled=attacks_running):
            addProjectDialog()
        if attackConfig.projectName and st.button(":green[Save Project]", key="save_project", use_container_width=True, disabled=attacks_running):
            try:
                attackConfig.saveConfig()
            except OSError as error:
                st.error(str(error))
            else:
                st.toast(":green[Saved to project!]", icon="👍", duration=2)
        if projects and st.button(":red[Delete Project]", key="delete_project", use_container_width=True, disabled=attacks_running):
            confirmDeleteProject(selectedProject)

    st.divider()
    st.subheader("Dataset")
    with st.container(border=True):
        selectedDataset = st.selectbox(
            "Select Dataset",
            options=datasetUtils.getDatasetNames(),
            disabled=attacks_running,
        )
        datasetSpec = featuresUtils.getDatasetSpec(selectedDataset)
        st.caption(
            f"{datasetSpec.get('description', selectedDataset)} | "
            f"Classes: {datasetSpec['classes']} | Images: {datasetSpec['count']:,}"
        )
        datasetControls = st.empty()

    st.divider()
    st.subheader("Model")
    selectedModelName = None
    with st.container(border=True):
        if attackConfig.projectName:
            modelNames = featuresUtils.getModelNamesForDataset(selectedDataset)
            currentModel = attackConfig.config.get("model", "")
            if not modelNames:
                st.warning(f"No models have weights for {selectedDataset}.")
            else:
                selectedModelName = st.selectbox(
                    "Select Model",
                    options=modelNames,
                    index=modelNames.index(currentModel) if currentModel in modelNames else 0,
                    key=f"selected_model_{attackConfig.projectName}_{selectedDataset}",
                    disabled=attacks_running,
                )
                selectedModelSpec = featuresUtils.getModelSpec(selectedModelName, selectedDataset)
                selectedNormalization = featuresUtils.getNormalization(selectedModelSpec)
                normalizationText = (
                    f"mean {selectedNormalization['mean']}, std {selectedNormalization['std']}"
                    if selectedNormalization
                    else "none (raw [0, 1] pixels)"
                )
                st.caption(
                    f"{featuresUtils.getModelDescription(selectedModelName)} (weights for {selectedDataset})\n\n"
                    f"Input shape: {tuple(selectedModelSpec['input_shape'])} | "
                    f"Classes: {selectedModelSpec['num_classes']} | Normalization: {normalizationText}"
                )

            if selectedModelName and st.button("Load Model", key="load_model", use_container_width=True, disabled=attacks_running):
                progressBar = st.progress(0.0, text=f"Preparing {selectedModelName}...")

                def updateModelLoadProgress(fraction, text):
                    progressBar.progress(fraction, text=text)

                try:
                    loadedModelInfo = modelUtils.loadModel(selectedModelName, selectedDataset, updateModelLoadProgress)
                    attackConfig.config["model"] = selectedModelName
                    attackConfig.saveConfig()
                except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                    progressBar.empty()
                    st.error(str(error))
                else:
                    progressBar.empty()
                    st.session_state.loaded_model_info = loadedModelInfo
                    st.session_state.loadedModelName = selectedModelName
                    st.session_state.loadedModelDataset = selectedDataset
                    st.session_state.loadedModel = loadedModelInfo["model"]
                    st.session_state.modelNormalization = loadedModelInfo["normalization"]
                    clearEvaluationArtifacts()
                    st.toast(f":green[Loaded {selectedModelName} ({selectedDataset} weights) on CPU.]", icon="✅", duration=2)
                    st.rerun()

            loadedModelInfo = st.session_state.get("loaded_model_info")
            if loadedModelInfo and st.session_state.get("loadedModelName") == currentModel:
                infoLines = [
                    f"Loaded model: {currentModel} ({st.session_state.get('loadedModelDataset')} weights)",
                    f"CPU forward output shape: {loadedModelInfo.get('outputShape')}",
                ]
                if loadedModelInfo.get("checkpointSha256"):
                    infoLines.insert(1, f"Checkpoint SHA-256: {loadedModelInfo['checkpointSha256']}")
                st.success("\n".join(infoLines))
            elif selectedModelName:
                st.info("Click Load Model to load the selected model with the weights for this dataset.")
            elif modelNames:
                st.write(":red[No model selected.]")
        else:
            st.info("Select or create a project before choosing a model.")

    with datasetControls.container():
        modelForDataset = selectedModelName or ""
        compatibilityProblem = (
            featuresUtils.checkCompatibility(modelForDataset, selectedDataset) if modelForDataset else None
        )
        if compatibilityProblem:
            st.warning(compatibilityProblem)
        elif modelForDataset:
            st.warning(f"Images size will be "
                f"{tuple(featuresUtils.getModelSpec(modelForDataset, selectedDataset)['input_shape'])} "
                f"to ensure compatibility between {selectedDataset} and {modelForDataset}.")

        testSizeOption = st.radio(
            "Test Size",
            options=["Quick Test - 100 images", "Full Test - All images"],
            index=0,
            key="dataset_test_size",
            disabled=attacks_running,
        )

        previousTestSizeOption = st.session_state.get("loadedTestSizeOption")
        testSizeChanged = bool(previousTestSizeOption and previousTestSizeOption != testSizeOption)

        if testSizeChanged:
            clearEvaluationArtifacts()
            loadedFullDataset = st.session_state.get("loadedFullDataset")
            loadedFullDataLoader = st.session_state.get("loadedFullDataLoader")
            if loadedFullDataset is not None and loadedFullDataLoader is not None:
                selectedLoader, selectedIndices = createSelectedTestLoader(
                    loadedFullDataset,
                    loadedFullDataLoader,
                    testSizeOption,
                )
                st.session_state.loadedDataLoader = selectedLoader
                st.session_state.loadedDatasetIndices = selectedIndices
                st.session_state.loadedDatasetCount = len(selectedIndices)
                st.session_state.loadedTestSizeOption = testSizeOption

        loadDatasetClicked = st.button("Load Dataset", key="load_dataset", use_container_width=True, disabled=attacks_running)
        if loadDatasetClicked and compatibilityProblem:
            st.error(f"Cannot load {selectedDataset} for {modelForDataset}: {compatibilityProblem}")
        elif loadDatasetClicked:
            datasetsRoot = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "data",
                "datasets",
            )
            progressBar = st.progress(0.0, text=f"Preparing {selectedDataset}...")

            def updateDownloadProgress(fraction, text):
                progressBar.progress(fraction, text=text)

            try:
                datasetUtils.ensureDatasetDownloaded(selectedDataset, datasetsRoot, updateDownloadProgress)
                progressBar.progress(1.0, text=f"Loading {selectedDataset}...")
                targetImageShape = (
                    tuple(featuresUtils.getModelSpec(modelForDataset, selectedDataset)["input_shape"])
                    if modelForDataset
                    else tuple(datasetSpec["shape"])
                )
                testDataset, testLoader, classNames = datasetUtils.loadTestLoader(
                    selectedDataset,
                    datasetsRoot,
                    imageShape=targetImageShape,
                    numWorkers=0,
                )
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                progressBar.empty()
                st.error(str(error))
            else:
                progressBar.empty()
                selectedLoader, selectedIndices = createSelectedTestLoader(
                    testDataset,
                    testLoader,
                    testSizeOption,
                )
                st.session_state.loadedDatasetName = selectedDataset
                st.session_state.loadedFullDataset = testDataset
                st.session_state.loadedFullDataLoader = testLoader
                st.session_state.loadedDataset = testDataset
                st.session_state.loadedDataLoader = selectedLoader
                st.session_state.loadedDatasetIndices = selectedIndices
                st.session_state.loadedDatasetCount = len(selectedIndices)
                st.session_state.loadedTestSizeOption = testSizeOption
                st.session_state.loadedDatasetNumWorkers = int(testLoader.num_workers)
                st.session_state.loadedDatasetClasses = len(classNames)
                st.session_state.loadedDatasetClassNames = classNames
                sampleImage, _ = testDataset[0]
                st.session_state.loadedDatasetImageShape = tuple(sampleImage.shape)
                clearEvaluationArtifacts()
                st.toast(f":green[{selectedDataset} loaded successfully.]", icon="✅", duration=2)

        if st.session_state.get("loadedDatasetName"):
            imageCount = st.session_state.get("loadedDatasetCount", 0)
            classCount = st.session_state.get("loadedDatasetClasses", 0)
            loadedTestSizeOption = st.session_state.get("loadedTestSizeOption", "Quick Test - 100 images")
            loadedNumWorkers = st.session_state.get("loadedDatasetNumWorkers", 0)
            imageShape = st.session_state.get("loadedDatasetImageShape", (0, 0, 0))
            channels = imageShape[0] if len(imageShape) == 3 else 0
            height = imageShape[1] if len(imageShape) == 3 else 0
            width = imageShape[2] if len(imageShape) == 3 else 0
            colorMode = "RGB" if channels == 3 else f"{channels} channels"

            st.success(
                "\n".join(
                    [
                        "Dataset loaded successfully",
                        f"Dataset name: {st.session_state.get('loadedDatasetName')}",
                        f"Selected test size: {loadedTestSizeOption}",
                        f"DataLoader workers: {loadedNumWorkers}",
                        f"Number of images selected and loaded: {imageCount}",
                        f"Number of classes: {classCount}",
                        f"Image dimensions: {height} x {width} pixels, {colorMode}",
                    ]
                )
            )

    attacks = attackConfig.getAttacks()

st.title("Attack List")

col1, col2 = st.columns([0.5, 0.5])

with col1:
    if attackConfig.projectName and st.button("Add Attack", use_container_width=True, key="add_attack_btn", disabled=st.session_state.get("attacks_running", False)):
        addAttack()
with col2:
    if attacks and st.button(":blue[Run Attacks]", use_container_width=True, key="run_attacks_btn"):
        if not attackConfig.projectName:
            st.toast(":red[Select a project first.]", icon="⚠️")
        elif not attackConfig.config.get("model"):
            st.toast(":red[Select a model first.]", icon="⚠️")
        elif st.session_state.get("loadedModelName") != attackConfig.config.get("model"):
            st.toast(":red[Load the model by clicking the load button.]", icon="⚠️")
        elif not st.session_state.get("loadedModel"):
            st.toast(":red[Load the model by clicking the load button.]", icon="⚠️")
        elif not st.session_state.get("loadedDataLoader"):
            st.toast(":red[Load a dataset first.]", icon="⚠️")
        elif featuresUtils.checkCompatibility(
            attackConfig.config["model"], st.session_state.get("loadedDatasetName")
        ) or st.session_state.get("loadedModelDataset") != st.session_state.get("loadedDatasetName"):
            st.toast(
                ":red[The loaded model's weights are for a different dataset than the loaded one. "
                "Load the model and dataset for the same dataset.]",
                icon="⚠️",
            )
        elif tuple(st.session_state.get("loadedDatasetImageShape", ())) != tuple(
            featuresUtils.getModelSpec(
                attackConfig.config["model"], st.session_state.get("loadedDatasetName")
            )["input_shape"]
        ):
            st.toast(
                ":red[The loaded dataset's image size does not match the model's input size. Reload the dataset.]",
                icon="⚠️",
            )
        elif not attackConfig.isSaved():
            st.toast(":red[Save your configuration first by clicking 'Save Project'.]", icon="⚠️")
        else:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            st.session_state.attackRunStartPerf = time.perf_counter()
            st.session_state.attacks_running = True
            st.rerun()

# Attack Configs
st.divider()
if len(attacks) > 0:
    for attackInfo in attacks:
        displayName = attackInfo.get('displayName', f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
        
        with st.container(border=True):
            # Get execution time info upfront
            timingEntries = st.session_state.get("attackResults", {}).get("attackTimings", {})
            timingInfo = timingEntries.get(str(attackInfo.get("attackID"))) if isinstance(timingEntries, dict) else None
            timingStatus = timingInfo.get("status") if isinstance(timingInfo, dict) else None
            elapsedSeconds = timingInfo.get("executionTimeSeconds") if isinstance(timingInfo, dict) else None
            
            # Display name with execution time
            if timingStatus == "completed" and isinstance(elapsedSeconds, (int, float)):
                st.markdown(f"### {displayName} · ⏱️ {elapsedSeconds:.2f}s")
            elif timingStatus == "failed":
                st.markdown(f"### {displayName} · ❌ Failed")
            else:
                st.markdown(f"### {displayName}")
            
            # Main row: parameters expander and delete button
            col_params, col_delete = st.columns([2, 0.5], gap="small")
            
            with col_params:
                with st.expander("Details", expanded=False):
                    st.markdown(f"**Library:** {attackInfo.get('attackLib', '')}")
                    st.markdown(f"**Attack Name:** {attackInfo.get('attackName', '')}")
                    attackParams = attackInfo.get("attackParams", {})
                    if isinstance(attackParams, dict) and attackParams:
                        for paramKey, paramValue in attackParams.items():
                            label = formatAttackParamLabel(str(paramKey))
                            st.markdown(f"- {label}: `{paramValue}`")
                    else:
                        st.caption("No parameters configured")
                
            
            with col_delete:
                if st.button(
                    ":red[Delete Attack]",
                    key=f"delete_{attackInfo['attackID']}",
                    use_container_width=True,
                    disabled=st.session_state.get("attacks_running", False),
                ):
                    attackConfig.deleteAttack(attackInfo["attackID"])
                    clearEvaluationArtifacts()
                    st.rerun()
            
            # Review images expander
            canReview, reviewData, reviewDisabledReason = getAttackReviewAvailability(attackInfo)
            
            if canReview:
                with st.expander("Review Generated Images", expanded=False):
                    reviewGeneratedImagesDialog(attackInfo, reviewData)
else:
    st.text("You haven't added any attacks yet!")

# Progress/Status box at the bottom
st.divider()
if st.session_state.get("attacks_running", False):
    st.session_state.attacks_running = False
    status_placeholder = st.empty()
    runAttacksAndGenerateResults(status_placeholder)

# Results will go here and some nice graphs :)
results = st.session_state.get("attackResults")

if results:
    graphUtils.displayResults(results)
    graphUtils.displayAttackExecutionTimes(results)
