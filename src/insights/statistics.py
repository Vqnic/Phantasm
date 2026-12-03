from scipy.stats import binomtest

CONFIDENCE_LEVEL = 0.95
SIGNIFICANCE_LEVEL = 0.05


def computeProportionConfidenceInterval(successes, total, method="wilson"):
    # Two-sided confidence interval for a binomial proportion ("wilson" or "exact" for Clopper-Pearson).
    if total <= 0:
        return None
    interval = binomtest(int(successes), int(total)).proportion_ci(
        confidence_level=CONFIDENCE_LEVEL, method=method
    )
    return float(interval.low), float(interval.high)


def computeMcNemarExact(discordantFirst, discordantSecond):
    # Exact McNemar test from the two discordant-cell counts; returns the two-sided p-value.
    discordantTotal = discordantFirst + discordantSecond
    if discordantTotal == 0:
        return 1.0
    return float(binomtest(int(discordantFirst), int(discordantTotal), 0.5).pvalue)


def hasPerSampleData(attackEntry):
    cleanRight = attackEntry.get("perSampleCleanCorrect")
    advRight = attackEntry.get("perSampleAdvCorrect")
    return (
        isinstance(cleanRight, list)
        and isinstance(advRight, list)
        and len(cleanRight) == len(advRight)
        and len(cleanRight) > 0
    )


def computeCleanVsAdversarialMcNemar(attackEntry):
    # McNemar test of clean vs adversarial correctness on the same samples.
    cleanRight = attackEntry["perSampleCleanCorrect"]
    advRight = attackEntry["perSampleAdvCorrect"]
    degraded = sum(1 for clean, adv in zip(cleanRight, advRight) if clean and not adv)
    improved = sum(1 for clean, adv in zip(cleanRight, advRight) if not clean and adv)
    return {
        "degraded": degraded,
        "improved": improved,
        "pValue": computeMcNemarExact(degraded, improved),
    }


def computePairwiseAttackMcNemar(firstEntry, secondEntry):
    # McNemar test comparing the adversarial correctness of two attacks on the same samples.
    firstRight = firstEntry["perSampleAdvCorrect"]
    secondRight = secondEntry["perSampleAdvCorrect"]
    if len(firstRight) != len(secondRight):
        return None
    onlyFirstRight = sum(1 for a, b in zip(firstRight, secondRight) if a and not b)
    onlySecondRight = sum(1 for a, b in zip(firstRight, secondRight) if not a and b)
    return {
        "onlyFirstRight": onlyFirstRight,
        "onlySecondRight": onlySecondRight,
        "pValue": computeMcNemarExact(onlyFirstRight, onlySecondRight),
    }


def holmAdjustedPValues(pValues):
    # Holm-Bonferroni step-down adjustment for multiple comparisons.
    comparisonCount = len(pValues)
    sortedIndices = sorted(range(comparisonCount), key=lambda i: pValues[i])
    adjusted = [0.0] * comparisonCount
    runningMax = 0.0
    for rank, originalIndex in enumerate(sortedIndices):
        value = min(1.0, (comparisonCount - rank) * pValues[originalIndex])
        runningMax = max(runningMax, value)
        adjusted[originalIndex] = runningMax
    return adjusted


def buildStatisticalTestSummary(results):
    """
    Compute all statistical test results for the attacks in a results dict.

    Returns None when no attack has per-sample data. Otherwise returns a dict with:
    - eligibleAttacks / skippedCount
    - baseline clean accuracy estimate, interval and sample count
    - confidenceIntervals: per-attack Wilson intervals for robust accuracy and attack success rate
    - cleanVsAdversarial: per-attack exact McNemar results against the clean predictions
    - pairwise: attack-vs-attack exact McNemar results with Holm-adjusted p-values; "stronger"
      references the significantly stronger attack entry, or None when not significant
    """
    attacks = results.get("attacks", []) if isinstance(results, dict) else []
    eligibleAttacks = [a for a in attacks if hasPerSampleData(a) and a.get("total", 0) > 0]
    if not eligibleAttacks:
        return None

    baseline = eligibleAttacks[0]
    summary = {
        "eligibleAttacks": eligibleAttacks,
        "skippedCount": len(attacks) - len(eligibleAttacks),
        "baselineCleanAccuracy": baseline["cleanCorrect"] / baseline["total"],
        "baselineCleanAccuracyInterval": computeProportionConfidenceInterval(
            baseline["cleanCorrect"], baseline["total"]
        ),
        "baselineSampleCount": baseline["total"],
        "confidenceIntervals": [],
        "cleanVsAdversarial": [],
        "pairwise": [],
    }

    for attackEntry in eligibleAttacks:
        summary["confidenceIntervals"].append(
            {
                "attack": attackEntry,
                "robustAccuracyInterval": computeProportionConfidenceInterval(
                    attackEntry["advCorrect"], attackEntry["total"]
                ),
                "attackSuccessInterval": computeProportionConfidenceInterval(
                    attackEntry["flipped"], attackEntry["cleanCorrect"]
                ),
            }
        )
        summary["cleanVsAdversarial"].append(
            {"attack": attackEntry, **computeCleanVsAdversarialMcNemar(attackEntry)}
        )

    pairwiseResults = []
    for firstIndex in range(len(eligibleAttacks)):
        for secondIndex in range(firstIndex + 1, len(eligibleAttacks)):
            firstEntry = eligibleAttacks[firstIndex]
            secondEntry = eligibleAttacks[secondIndex]
            outcome = computePairwiseAttackMcNemar(firstEntry, secondEntry)
            if outcome is not None:
                pairwiseResults.append({"first": firstEntry, "second": secondEntry, **outcome})

    adjustedPValues = holmAdjustedPValues([row["pValue"] for row in pairwiseResults])
    for row, adjustedPValue in zip(pairwiseResults, adjustedPValues):
        row["adjustedPValue"] = adjustedPValue
        if adjustedPValue < SIGNIFICANCE_LEVEL:
            row["stronger"] = (
                row["second"] if row["second"]["advCorrect"] < row["first"]["advCorrect"] else row["first"]
            )
        else:
            row["stronger"] = None
    summary["pairwise"] = pairwiseResults

    return summary
