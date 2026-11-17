import hashlib
import io
import json
import os
import time
import zipfile

import streamlit as st

import torch
import plotly.graph_objects as go
from PIL import Image
from torch.utils.data import DataLoader, Subset

import attacker
import configManager
import datasetUtils
import modelUtils
import validationUtils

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
                        retainedPairs = attacker.collectRetainedImagePairs(
                            model,
                            dataLoader,
                            advExamples,
                            datasetIndices,
                            normalization,
                            device,
                            maxPairs=20,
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

    donut_width = 0.1
    gap = 0.005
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
            )
        )
        annotations.append(
            dict(text=title, x=start + donut_width / 2, y=0.5, showarrow=False, font=dict(size=12), xanchor="center", yanchor="middle")
        )
    fig.update_layout(
        annotations=annotations,
        margin=dict(t=15, b=15, l=0, r=15),
        height=280,
    )
    return fig


def displayDonutResults(attacks):
    # Display only the classification breakdown donuts.
    st.subheader("Classification Breakdown")
    st.plotly_chart(buildDonutFigure(attacks), use_container_width=True, config={"displayModeBar": False})


def displayResults(results):
    # Display only the attack accuracy comparison graph.
    cleanAccuracy = results.get("cleanAccuracy", 0)
    attacks = results.get("attacks", [])
    
    if not attacks:
        st.warning("No attacks completed successfully. Check error messages above.")
        return
    
    # Check if any attack is missing 'cleanCorrect' field, indicating older results
    if any("cleanCorrect" not in a for a in attacks):
        st.info("These results are from an older run. Click Run Attacks again to refresh them.")
        return
    
    # Pool of bright colors for each attack
    bright_colors = [
        "#ef4444",  # Bright Red
        "#45B7D1",  # Bright Blue
        "#FFA07A",  # Light Salmon
        "#F7DC6F",  # Bright Yellow
        "#BB8FCE",  # Bright Purple
        "#A8E6CF",  # Light Green
    ]
    
    attackLabels = [a.get("displayName", f"{a['attackLib']}<br>{a['attackName']}") for a in attacks]
    
    accuracies = [cleanAccuracy] + [a["robustAccuracy"] for a in attacks]
    # Green for clean, then cycle through bright colors for each attack
    bar_colors = ["#22c55e"] + [bright_colors[i % len(bright_colors)] for i in range(len(attacks))]
    
    fig = go.Figure(
        go.Bar(
            x=["Clean"] + attackLabels,
            y=accuracies,
            marker_color=bar_colors,
            text=[f"{value * 100:.1f}%" for value in accuracies],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Accuracy Across Attacks",
        yaxis=dict(title="Accuracy", range=[0, 1.1], tickformat=".0%"),
        xaxis=dict(title="Attack")
    )
    st.plotly_chart(fig, use_container_width=True)

    # Second graph: successful adversarial samples (originally correct, now misclassified) per attack
    successCounts = [a["flipped"] for a in attacks]
    attackColors = bar_colors[1:]

    countFig = go.Figure(
        go.Bar(
            x=attackLabels,
            y=successCounts,
            marker_color=attackColors,
            text=[str(count) for count in successCounts],
            textposition="outside",
        )
    )
    countFig.update_layout(
        title="Successful Adversarial Samples Across Attacks",
        yaxis=dict(title="Successful Samples", range=[0, max(successCounts + [1]) * 1.1]),
        xaxis=dict(title="Attack")
    )
    st.plotly_chart(countFig, use_container_width=True)


def displayAttackExecutionTimes(results):
    timingEntries = results.get("attackTimings", {}) if isinstance(results, dict) else {}
    timingSummary = results.get("timingSummary", {}) if isinstance(results, dict) else {}
    if not isinstance(timingEntries, dict) or not timingEntries:
        return

    st.subheader("Attack Execution Time")
    if isinstance(timingSummary, dict) and timingSummary:
        buttonToEvaluationLatencySeconds = timingSummary.get("buttonToEvaluationLatencySeconds")
        evaluationComputeSeconds = timingSummary.get("evaluationComputeSeconds")
        totalButtonToCompletionSeconds = timingSummary.get("totalButtonToCompletionSeconds")
        dataLoaderNumWorkers = timingSummary.get("dataLoaderNumWorkers")

        if not isinstance(evaluationComputeSeconds, (int, float)):
            evaluationComputeSeconds = timingSummary.get("totalEvaluationSeconds")
        if not isinstance(totalButtonToCompletionSeconds, (int, float)):
            totalButtonToCompletionSeconds = timingSummary.get("totalEvaluationSeconds")

        attackGenerationSeconds = timingSummary.get("attackGenerationSeconds")
        otherEvaluationSeconds = timingSummary.get("otherEvaluationSeconds")
        detailedStageTimings = timingSummary.get("detailedStageTimings", {})
        unaccountedEvaluationOverheadSeconds = timingSummary.get("unaccountedEvaluationOverheadSeconds")
        timingBoundaryResidualSeconds = timingSummary.get("timingBoundaryResidualSeconds")
        stageAccountingResidualSeconds = timingSummary.get("stageAccountingResidualSeconds")
        functionWallClockDiagnostics = timingSummary.get("functionWallClockDiagnostics", [])
        outsideAttackAndHelperFunctionsSeconds = timingSummary.get("outsideAttackAndHelperFunctionsSeconds")

        if isinstance(totalButtonToCompletionSeconds, (int, float)):
            st.markdown(f"**Total Button-to-Completion Time:** {totalButtonToCompletionSeconds:.2f} seconds")
        else:
            st.markdown("**Total Button-to-Completion Time:** N/A (button timestamp unavailable)")

        if isinstance(buttonToEvaluationLatencySeconds, (int, float)):
            st.markdown(f"**Button-to-Evaluation Latency:** {buttonToEvaluationLatencySeconds:.2f} seconds")
        else:
            st.markdown("**Button-to-Evaluation Latency:** N/A (button timestamp unavailable)")

        if isinstance(evaluationComputeSeconds, (int, float)):
            st.markdown(f"**Evaluation Compute Time:** {evaluationComputeSeconds:.2f} seconds")

        if isinstance(dataLoaderNumWorkers, int):
            st.markdown(f"**DataLoader Workers Used:** {dataLoaderNumWorkers}")

        if isinstance(attackGenerationSeconds, (int, float)):
            st.markdown(f"**Total Attack Generation Time:** {attackGenerationSeconds:.2f} seconds")
        if isinstance(otherEvaluationSeconds, (int, float)):
            st.markdown(f"**Other Evaluation Processing Time:** {otherEvaluationSeconds:.2f} seconds")

        if isinstance(timingBoundaryResidualSeconds, (int, float)):
            st.caption(
                "Timing boundary check delta "
                f"(Button-to-Evaluation Latency + Evaluation Compute Time - Total Button-to-Completion Time): "
                f"{(-timingBoundaryResidualSeconds):.6f} seconds"
            )
        if isinstance(stageAccountingResidualSeconds, (int, float)):
            st.caption(
                "Stage accounting check delta "
                f"(Detailed Stages + Unaccounted Evaluation Overhead - Evaluation Compute Time): "
                f"{(-stageAccountingResidualSeconds):.6f} seconds"
            )

        if isinstance(evaluationComputeSeconds, (int, float)) and evaluationComputeSeconds > 0 and isinstance(detailedStageTimings, dict):
            stageRows = [
                {
                    "Processing stage": "Attack Generation",
                    "Duration (seconds)": detailedStageTimings.get("attackGenerationSeconds", 0.0),
                },
                {
                    "Processing stage": "Clean Model Inference / Baseline Predictions",
                    "Duration (seconds)": detailedStageTimings.get("cleanModelInferenceSeconds", 0.0),
                },
                {
                    "Processing stage": "Adversarial Model Inference",
                    "Duration (seconds)": detailedStageTimings.get("adversarialModelInferenceSeconds", 0.0),
                },
                {
                    "Processing stage": "Accuracy and Metric Calculations",
                    "Duration (seconds)": detailedStageTimings.get("accuracyMetricCalculationSeconds", 0.0),
                },
                {
                    "Processing stage": "Image Pair Retention / Processing",
                    "Duration (seconds)": detailedStageTimings.get("imagePairRetentionProcessingSeconds", 0.0),
                },
                {
                    "Processing stage": "Batch Preparation / Tensor Transfers",
                    "Duration (seconds)": detailedStageTimings.get("batchPreparationSeconds", 0.0),
                },
                {
                    "Processing stage": "DataLoader Batch Fetch / Iteration Wait",
                    "Duration (seconds)": detailedStageTimings.get("dataLoaderFetchSeconds", 0.0),
                },
                {
                    "Processing stage": "Model Preparation / Wrapping",
                    "Duration (seconds)": detailedStageTimings.get("modelPreparationSeconds", 0.0),
                },
                {
                    "Processing stage": "Evaluation Orchestration / Result Assembly",
                    "Duration (seconds)": detailedStageTimings.get("evaluationOrchestrationSeconds", 0.0),
                },
                {
                    "Processing stage": "Unaccounted Evaluation Overhead",
                    "Duration (seconds)": float(unaccountedEvaluationOverheadSeconds or 0.0),
                },
            ]

            tableRows = []
            for row in stageRows:
                durationValue = float(row["Duration (seconds)"])
                percentOfTotal = (durationValue / evaluationComputeSeconds) * 100.0
                tableRows.append(
                    {
                        "Processing stage": row["Processing stage"],
                        "Duration in seconds": f"{durationValue:.2f}",
                        "Percentage of evaluation compute time": f"{percentOfTotal:.2f}%",
                    }
                )

            st.table(tableRows)

            if isinstance(functionWallClockDiagnostics, list) and functionWallClockDiagnostics:
                diagnosticRows = []
                for row in functionWallClockDiagnostics:
                    functionName = str(row.get("functionName", ""))
                    totalFunctionSeconds = float(row.get("totalFunctionSeconds", 0.0))
                    internallyMeasuredSeconds = float(row.get("internallyMeasuredSeconds", 0.0))
                    unmeasuredInternalSeconds = float(row.get("unmeasuredInternalSeconds", 0.0))
                    dataLoaderPassCount = int(row.get("dataLoaderPassCount", 0))
                    diagnosticRows.append(
                        {
                            "Function name": functionName,
                            "DataLoader passes": dataLoaderPassCount,
                            "Total function duration (s)": f"{totalFunctionSeconds:.2f}",
                            "Internally measured time (s)": f"{internallyMeasuredSeconds:.2f}",
                            "Unmeasured internal time (s)": f"{unmeasuredInternalSeconds:.2f}",
                        }
                    )

                st.markdown("**Whole-Function Diagnostics**")
                st.table(diagnosticRows)

            if isinstance(outsideAttackAndHelperFunctionsSeconds, (int, float)):
                st.markdown(
                    "**Remaining Time Outside Attack Generation and Helper Functions:** "
                    f"{outsideAttackAndHelperFunctionsSeconds:.2f} seconds"
                )

    timingRows = []
    for timingInfo in timingEntries.values():
        displayName = timingInfo.get("displayName") or f"{timingInfo.get('attackLib', '')} {timingInfo.get('attackName', '')}"
        status = timingInfo.get("status", "unknown")
        elapsedSeconds = timingInfo.get("executionTimeSeconds")
        durationText = f"{elapsedSeconds:.2f} seconds" if isinstance(elapsedSeconds, (int, float)) else "N/A"
        if status != "completed":
            durationText = f"Failed ({durationText})"

        timingRows.append(
            {
                "Attack": displayName,
                "Library": timingInfo.get("attackLib", ""),
                "Duration": durationText,
            }
        )

    for row in timingRows:
        st.markdown(f"- **{row['Attack']}** ({row['Library']}): Attack Generation Time: {row['Duration']}")


@st.dialog("Add a new project")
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


@st.dialog("Review Generated Images")
def reviewGeneratedImagesDialog(attackInfo, reviewData=None):
    displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
    st.markdown(f"**Display Name:** {displayName}")
    st.markdown(f"**Library:** {attackInfo.get('attackLib', '')}")
    st.markdown(f"**Attack Type:** {attackInfo.get('attackName', '')}")
    st.markdown(f"**Attack ID:** {attackInfo.get('attackID', '')}")

    attackParams = attackInfo.get("attackParams", {})
    st.markdown("**Parameters**")
    if isinstance(attackParams, dict) and attackParams:
        for paramKey, paramValue in attackParams.items():
            label = formatAttackParamLabel(str(paramKey))
            st.markdown(f"- **{label}:** {paramValue}")
    else:
        st.caption("No parameters configured")

    retainedPairs = []
    if isinstance(reviewData, dict):
        retainedPairs = reviewData.get("pairs", [])

    if not isinstance(retainedPairs, list) or len(retainedPairs) == 0:
        st.info("No retained image pairs are available for this attack yet.")
        return

    cifar10ClassNames = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]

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
    selectedPair = filteredPairs[sampleOptions.index(selectedSampleLabel)]

    groundTruth = int(selectedPair.get("label", -1))
    cleanPrediction = int(selectedPair.get("cleanPrediction", -1))
    adversarialPrediction = int(selectedPair.get("adversarialPrediction", -1))
    datasetIndex = selectedPair.get("datasetIndex", "?")
    attackSucceeded = bool(selectedPair.get("attackSucceeded"))

    def className(classIndex):
        if 0 <= classIndex < len(cifar10ClassNames):
            return cifar10ClassNames[classIndex]
        return f"Unknown ({classIndex})"

    st.markdown(f"**Dataset Index:** {datasetIndex}")
    st.markdown(f"**Ground Truth:** {groundTruth} ({className(groundTruth)})")
    st.markdown(f"**Clean Prediction:** {cleanPrediction} ({className(cleanPrediction)})")
    st.markdown(
        f"**Adversarial Prediction:** {adversarialPrediction} ({className(adversarialPrediction)})"
    )
    st.markdown(f"**Attack Succeeded:** {'Yes' if attackSucceeded else 'No'}")

    originalImage = selectedPair.get("originalImage")
    adversarialImage = selectedPair.get("adversarialImage")
    if not isinstance(originalImage, torch.Tensor) or not isinstance(adversarialImage, torch.Tensor):
        st.info("Retained image tensors are unavailable for this sample.")
        return

    originalImageToDisplay = originalImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    adversarialImageToDisplay = adversarialImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()

    originalColumn, adversarialColumn = st.columns(2)
    with originalColumn:
        st.markdown("**Original Image**")
        st.image(originalImageToDisplay, use_container_width=True)
    with adversarialColumn:
        st.markdown("**Adversarial Image**")
        st.image(adversarialImageToDisplay, use_container_width=True)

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

    def tensorToPngBytes(imageTensor):
        imageArray = imageTensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        imageUint8 = (imageArray * 255.0).round().clip(0, 255).astype("uint8")
        image = Image.fromarray(imageUint8)
        imageBuffer = io.BytesIO()
        image.save(imageBuffer, format="PNG")
        return imageBuffer.getvalue()

    try:
        originalPngBytes = tensorToPngBytes(originalImage)
        adversarialPngBytes = tensorToPngBytes(adversarialImage)
    except Exception:
        st.info("Selected sample cannot be exported because image data is invalid.")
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

    st.download_button(
        "Download Selected Image Pair",
        data=zipBytes,
        file_name=f"{fileStem}.zip",
        mime="application/zip",
        key=f"download_pair_{attackInfo.get('attackID')}_{datasetIndex}",
        use_container_width=True,
    )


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
            libraryOptions = ("FGSM", "PGD") # Attacks offered by ART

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
    st.subheader("PyTorch Model")
    with st.container(border=True):
        if attackConfig.projectName:
            currentModel = attackConfig.config.get("model", "")
            if currentModel:
                st.write(f"Current model: `{currentModel}`")
                if st.button("Change Model", key="change_pytorch_model", use_container_width=True, disabled=attacks_running):
                    st.session_state.model_upload_version = (
                        st.session_state.get("model_upload_version", 0) + 1
                    )
                    attackConfig.config["model"] = ""
                    try:
                        attackConfig.saveConfig()
                    except OSError as error:
                        st.error(str(error))
                    else:
                        st.session_state.pop("processed_model_upload", None)
                        st.session_state.pop("model_upload_error", None)
                        st.session_state.pop("loaded_pretrained_model_info", None)
                        clearEvaluationArtifacts()
                        st.rerun()
            else:
                st.write(":red[No model selected.]")

            modelSourceOptions = ("Pretrained CIFAR-10 ResNet-18", "Upload Custom PyTorch Model")
            defaultModelSourceIndex = 0 if currentModel == modelUtils.PRETRAINED_MODEL_CONFIG_NAME else 1
            modelSource = st.radio(
                "Model Source",
                modelSourceOptions,
                index=defaultModelSourceIndex,
                key=f"model_source_{attackConfig.projectName}",
            )

            if modelSource == "Pretrained CIFAR-10 ResNet-18":
                st.caption(
                    "CIFAR-10 normalization for later inference: "
                    "mean [0.4914, 0.4822, 0.4465], std [0.2471, 0.2435, 0.2616]."
                )
                if st.button("Load Pretrained CIFAR-10 ResNet-18", key="load_pretrained_resnet18", use_container_width=True, disabled=attacks_running):
                    checkpointPath = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "data",
                        "pretrained_models",
                        "resnet18.pt",
                    )
                    try:
                        loadedPretrained = modelUtils.loadPretrainedCifar10Resnet18(
                            checkpointPath,
                            modelUtils.PRETRAINED_MODEL_SHA256,
                        )
                        attackConfig.config["model"] = modelUtils.PRETRAINED_MODEL_CONFIG_NAME
                        attackConfig.saveConfig()
                    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                        st.error(str(error))
                    else:
                        st.session_state.loaded_pretrained_model_info = loadedPretrained
                        st.session_state.loadedModel = loadedPretrained["model"]
                        st.session_state.modelNormalization = loadedPretrained["normalization"]
                        st.session_state.pop("model_upload_error", None)
                        clearEvaluationArtifacts()
                        st.toast(":green[Loaded pretrained CIFAR-10 ResNet-18 on CPU.]", icon="✅", duration=2)
                        st.rerun()

                loadedPretrainedInfo = st.session_state.get("loaded_pretrained_model_info")
                if currentModel == modelUtils.PRETRAINED_MODEL_CONFIG_NAME and loadedPretrainedInfo:
                    outputShape = loadedPretrainedInfo.get("outputShape")
                    st.success(
                        "\n".join(
                            [
                                f"Selected model: {modelUtils.PRETRAINED_MODEL_DISPLAY_NAME}",
                                f"Checkpoint SHA-256: {loadedPretrainedInfo.get('checkpointSha256', 'Unknown')}",
                                f"CPU forward output shape: {outputShape}",
                            ]
                        )
                    )
                elif currentModel == modelUtils.PRETRAINED_MODEL_CONFIG_NAME:
                    st.info("Pretrained model is selected for this project. Click load to validate and cache it.")

            elif modelSource == "Upload Custom PyTorch Model":
                uploadVersion = st.session_state.get("model_upload_version", 0)
                uploadKey = f"pytorch_model_upload_{attackConfig.projectName}_{uploadVersion}"
                uploadedModel = st.file_uploader(
                    "PyTorch model file (.pt or .pth)",
                    type=["pt", "pth"],
                    key=uploadKey,
                )
                if uploadedModel is not None:
                    modelBytes = uploadedModel.getvalue()
                    uploadFingerprint = (
                        attackConfig.projectName,
                        uploadedModel.name,
                        hashlib.sha256(modelBytes).hexdigest(),
                    )
                    if st.session_state.get("processed_model_upload") != uploadFingerprint:
                        try:
                            validationUtils.validatePytorchModel(modelBytes)
                            modelName = attackConfig.saveModel(uploadedModel.name, modelBytes)
                            attackConfig.saveConfig()
                        except (OSError, ValueError) as error:
                            st.session_state.model_upload_error = str(error)
                        else:
                            st.session_state.pop("model_upload_error", None)
                            st.session_state["processed_model_upload"] = uploadFingerprint
                            st.session_state.pop("loaded_pretrained_model_info", None)
                            clearEvaluationArtifacts()
                            st.toast(f":green[Selected {modelName} for this project!]", icon="👍", duration=2)
                            st.rerun()
                    elif st.session_state.get("model_upload_error"):
                        st.error(st.session_state.model_upload_error)
        else:
            st.info("Select or create a project before choosing a model.")

    st.divider()
    st.subheader("Dataset Selection")
    with st.container(border=True):
        if "dataset_num_workers_option" not in st.session_state:
            st.session_state.dataset_num_workers_option = int(st.session_state.get("loadedDatasetNumWorkers", 8))

        selectedDataset = st.selectbox(
            "Select Dataset",
            options=["CIFAR-10"],
            disabled=attacks_running,
        )  # Will let them select a predefined dataset to use for the attacks. (temporarily only cifar-10)

        selectedNumWorkers = int(
            st.selectbox(
                "Developer: DataLoader workers",
                options=[8, 0],
                key="dataset_num_workers_option",
                disabled=attacks_running,
                help="Temporary test control for worker-count experiments.",
            )
        )

        testSizeOption = st.radio(
            "Test Size",
            options=["Quick Test - 100 images", "Full Test - 10,000 images"],
            index=0,
            key="dataset_test_size",
            disabled=attacks_running,
        )

        previousTestSizeOption = st.session_state.get("loadedTestSizeOption")
        loadedNumWorkers = st.session_state.get("loadedDatasetNumWorkers")
        testSizeChanged = bool(previousTestSizeOption and previousTestSizeOption != testSizeOption)
        workerCountChanged = loadedNumWorkers is not None and int(loadedNumWorkers) != selectedNumWorkers

        if testSizeChanged or workerCountChanged:
            clearEvaluationArtifacts()
            loadedFullDataset = st.session_state.get("loadedFullDataset")
            loadedFullDataLoader = st.session_state.get("loadedFullDataLoader")
            if loadedFullDataset is not None and loadedFullDataLoader is not None:
                fullLoaderForSelection = loadedFullDataLoader
                if workerCountChanged:
                    fullLoaderForSelection = DataLoader(
                        loadedFullDataset,
                        batch_size=loadedFullDataLoader.batch_size,
                        num_workers=selectedNumWorkers,
                        shuffle=False,
                    )
                    st.session_state.loadedFullDataLoader = fullLoaderForSelection

                selectedLoader, selectedIndices = createSelectedTestLoader(
                    loadedFullDataset,
                    fullLoaderForSelection,
                    testSizeOption,
                )
                st.session_state.loadedDataLoader = selectedLoader
                st.session_state.loadedDatasetIndices = selectedIndices
                st.session_state.loadedDatasetCount = len(selectedIndices)
                st.session_state.loadedTestSizeOption = testSizeOption
                st.session_state.loadedDatasetNumWorkers = int(fullLoaderForSelection.num_workers)
                if workerCountChanged:
                    st.toast(
                        f":green[Rebuilt DataLoader with {selectedNumWorkers} workers using cached CIFAR-10 data.]",
                        icon="✅",
                        duration=2,
                    )

        if st.button("Load Dataset", key="load_dataset", use_container_width=True, disabled=attacks_running):
            if selectedDataset == "CIFAR-10":
                datasetsRoot = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "data",
                    "datasets",
                )
                try:
                    cifar10TestDataset, cifar10TestLoader = datasetUtils.loadCifar10TestLoader(
                        datasetsRoot,
                        numWorkers=selectedNumWorkers,
                    )
                except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                    st.error(str(error))
                else:
                    selectedLoader, selectedIndices = createSelectedTestLoader(
                        cifar10TestDataset,
                        cifar10TestLoader,
                        testSizeOption,
                    )
                    st.session_state.loadedDatasetName = "CIFAR-10"
                    st.session_state.loadedFullDataset = cifar10TestDataset
                    st.session_state.loadedFullDataLoader = cifar10TestLoader
                    st.session_state.loadedDataset = cifar10TestDataset
                    st.session_state.loadedDataLoader = selectedLoader
                    st.session_state.loadedDatasetIndices = selectedIndices
                    st.session_state.loadedDatasetCount = len(selectedIndices)
                    st.session_state.loadedTestSizeOption = testSizeOption
                    st.session_state.loadedDatasetNumWorkers = int(cifar10TestLoader.num_workers)
                    st.session_state.loadedDatasetClasses = len(cifar10TestDataset.classes)
                    sampleImage, _ = cifar10TestDataset[0]
                    st.session_state.loadedDatasetImageShape = tuple(sampleImage.shape)
                    clearEvaluationArtifacts()
                    st.toast(":green[CIFAR-10 loaded successfully.]", icon="✅", duration=2)

        if st.session_state.get("loadedDatasetName") == "CIFAR-10":
            imageCount = st.session_state.get("loadedDatasetCount", 0)
            classCount = st.session_state.get("loadedDatasetClasses", 0)
            loadedTestSizeOption = st.session_state.get("loadedTestSizeOption", "Quick Test - 100 images")
            loadedNumWorkers = st.session_state.get("loadedDatasetNumWorkers", 8)
            imageShape = st.session_state.get("loadedDatasetImageShape", (3, 32, 32))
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

col1, col2, col_status = st.columns([0.5, 0.5, 2])

with col1:
    if attackConfig.projectName and st.button("Add Attack", use_container_width=True, key="add_attack_btn", disabled=st.session_state.get("attacks_running", False)):
        addAttack()
with col2:
    if attacks and st.button(":blue[Run Attacks]", use_container_width=True, key="run_attacks_btn"):
        if not attackConfig.projectName:
            st.toast(":red[Select a project first.]", icon="⚠️")
        elif not attackConfig.config.get("model"):
            st.toast(":red[Select a model first.]", icon="⚠️")
        elif not st.session_state.get("loadedModel"):
            st.toast(":red[Load the model by clicking the load button.]", icon="⚠️")
        elif not st.session_state.get("loadedDataLoader"):
            st.toast(":red[Load a dataset first.]", icon="⚠️")
        elif not attackConfig.isSaved():
            st.toast(":red[Save your configuration first by clicking 'Save Project'.]", icon="⚠️")
        else:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            st.session_state.attackRunStartPerf = time.perf_counter()
            st.session_state.attacks_running = True
            st.rerun()

# Status box on the right
with col_status:
    if st.session_state.get("attacks_running", False):
        st.session_state.attacks_running = False
        status_placeholder = st.empty()
        runAttacksAndGenerateResults(status_placeholder)

with st.container():
    # Attack Configs
    attackDisplay = st.container(height=500, border=False)
    with attackDisplay:
        if(len(attacks) > 0):
            for rowStart in range(0, len(attacks), 6):
                rowAttacks = attacks[rowStart:rowStart + 6]
                attackColumns = st.columns(6, gap="medium")
                for index, attackInfo in enumerate(rowAttacks):
                    with attackColumns[index]:
                        with st.container(border=True):
                            displayName = attackInfo.get('displayName', f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
                            st.markdown(f"### {displayName}")
                            with st.container(height=260):
                                st.markdown(f"**Library:** {attackInfo.get('attackLib', '')}")
                                st.markdown(f"**Attack Name:** {attackInfo.get('attackName', '')}")
                                st.markdown("**Parameters**")

                                attackParams = attackInfo.get("attackParams", {})
                                if isinstance(attackParams, dict) and attackParams:
                                    for paramKey, paramValue in attackParams.items():
                                        label = formatAttackParamLabel(str(paramKey))
                                        st.markdown(f"- **{label}:** {paramValue}")
                                else:
                                    st.caption("No parameters configured")

                                timingEntries = st.session_state.get("attackResults", {}).get("attackTimings", {})
                                timingInfo = timingEntries.get(str(attackInfo.get("attackID"))) if isinstance(timingEntries, dict) else None
                                if isinstance(timingInfo, dict):
                                    timingStatus = timingInfo.get("status")
                                    elapsedSeconds = timingInfo.get("executionTimeSeconds")
                                    if timingStatus == "completed" and isinstance(elapsedSeconds, (int, float)):
                                        st.caption(f"Execution Time: {elapsedSeconds:.2f} seconds")
                                    elif timingStatus == "failed":
                                        st.caption("Execution Time: Attack failed")

                            canReview, reviewData, reviewDisabledReason = getAttackReviewAvailability(attackInfo)
                            if st.button(
                                "Review Generated Images",
                                key=f"review_{attackInfo['attackID']}",
                                use_container_width=True,
                                disabled=st.session_state.get("attacks_running", False) or not canReview,
                                help=reviewDisabledReason if not canReview else None,
                            ):
                                reviewGeneratedImagesDialog(attackInfo, reviewData)

                            if st.button(
                                ":red[Delete Attack]",
                                key=f"delete_{attackInfo['attackID']}",
                                use_container_width=True,
                                disabled=st.session_state.get("attacks_running", False),
                            ):
                                attackConfig.deleteAttack(attackInfo["attackID"])
                                clearEvaluationArtifacts()
                                st.rerun()
        else:
            st.text(f"You haven't added any attacks yet!") #For when there's nothing

    # Results will go here and some nice graphs :)
    results = st.session_state.get("attackResults")
    
    if results:
        attacks_list = results.get("attacks", [])
        if attacks_list:
            displayDonutResults(results)
    
    if results:
        displayResults(results)
        displayAttackExecutionTimes(results)
