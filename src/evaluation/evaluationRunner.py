import time

import torch

import src.evaluation.attacker as attacker
from src.jobs.jobStore import JobCancelled


def runEvaluation(attackConfig, runConfig, dataLoader, model, normalization, evaluationContext,
                  datasetClassNames, datasetIndices, progress, runStarted, buttonClickStartTime=None,
                  cancellationCheck=None, publishRun=None):
    attacks = runConfig.get("attacks", [])
    if not attacks:
        raise ValueError("No attacks configured. Add attacks before running.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    useCudaTiming = device == "cuda"
    if useCudaTiming:
        torch.cuda.synchronize()
    evaluationStartTime = time.perf_counter()
    runId = None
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
        "datasetClassNames": datasetClassNames,
        "byAttackID": {},
    }
    
    try:
        runId = attackConfig.beginRun()
        runStarted(runId)
        # Evaluate clean accuracy
        orchestrationStart = time.perf_counter()
        progress("Evaluating clean accuracy...")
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
            cancellationCheck=cancellationCheck,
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
        progress(f"Clean accuracy: {cleanAccuracy:.2%}")
        stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart
                
        # Run each attack
        for index, attack in enumerate(attacks):
            orchestrationStart = time.perf_counter()
            attack_label = f"{attack['attackLib']} {attack['attackName']}"
            progress(f"Running {attack_label} ({index + 1} of {len(attacks)})...")
            timingKey = str(attack["attackID"])
            stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart

            if useCudaTiming:
                torch.cuda.synchronize()
            attackStartTime = time.perf_counter()
                    
            try:
                projectSeed = runConfig.get("seed")
                advExamples = attacker.runAttack(
                    model, dataLoader, attack, normalization, device, seed=projectSeed,
                    cancellationCheck=cancellationCheck,
                )
                if useCudaTiming:
                    torch.cuda.synchronize()
                elapsedSeconds = time.perf_counter() - attackStartTime
                totalAttackGenerationSeconds += elapsedSeconds

                outcomeBeforeSnapshot = snapshotInternalStageTimings()
                if useCudaTiming:
                    torch.cuda.synchronize()
                outcomeFunctionStart = time.perf_counter()
                outcome, predictions = attacker.evaluateAttackOutcome(
                    model,
                    dataLoader,
                    advExamples,
                    normalization,
                    device,
                    timingCollector=stageTimings,
                    cancellationCheck=cancellationCheck,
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
                        
                # Initialize storage directory for this attack within the staged run
                attackImageDir = attackConfig.getRunImageDir(runId, attack["attackID"])
                        
                # Use disk-based storage to retain ALL images
                retainedPairs = attacker.collectRetainedImagePairsWithDiskStorage(
                    dataLoader,
                    advExamples,
                    datasetIndices,
                    attackImageDir,
                    predictions,
                    timingCollector=stageTimings,
                    cancellationCheck=cancellationCheck,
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
                    "attackSignature": attackConfig.createAttackSignature(attack),
                    "pairs": retainedPairs,
                    "retainedCount": len(retainedPairs),
                }

                orchestrationStart = time.perf_counter()
                results["attacks"].append({
                    "attackID": attack["attackID"],
                    "attackSignature": attackConfig.createAttackSignature(attack),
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
                progress(f"{attack_label} complete")
                stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart
            except JobCancelled:
                raise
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
                progress(f"{attack_label} failed: {error}")
                stageTimings["evaluationOrchestrationSeconds"] += time.perf_counter() - orchestrationStart
                
        orchestrationStart = time.perf_counter()
        progress("Attacks complete; saving results...")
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
            "dataLoaderNumWorkers": int(getattr(dataLoader, "num_workers", 0)),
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
        
        if not results["attacks"]:
            raise RuntimeError("No attacks completed successfully; the previous results were preserved.")
        if publishRun:
            publishRun(runId, results, retainedImageCollections, runConfig)
        else:
            attackConfig.commitRun(runId, results, retainedImageCollections, runConfig)

        return runId

    except Exception:
        if runId is not None:
            attackConfig.abortRun(runId)
        raise
