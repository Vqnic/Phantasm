"""Displays for a finished run: what it evaluated, its graphs and its statistical tests."""
import streamlit as st

from src.insights import graphs, statistics
from src.ui.formatting import (
    escapeMarkdown,
    formatAttackStatLabel,
    formatStatInterval,
    formatStatPValue,
    formatTransformSteps,
)


def displayResults(results):
    displayRunContext(results, st.session_state.get("runCreatedAt"))
    graphs.displayResults(results)
    displayStatisticalTests(results)
    graphs.displayAttackExecutionTimes(results)


def displayRunContext(results, runCreatedAt):
    runContext = results.get("evaluationContext", {}) or {}
    contextParts = [str(part) for part in (runContext.get("datasetName"), runContext.get("model")) if part]
    datasetCount = runContext.get("datasetCount")
    if isinstance(datasetCount, int) and datasetCount > 0:
        contextParts.append(f"{datasetCount} images")
    if isinstance(runCreatedAt, str) and runCreatedAt:
        contextParts.append(f"Completed: {runCreatedAt} (local time)")
    if contextParts:
        st.caption("Run environment: " + " · ".join(contextParts))


def displayRunProvenance(provenance):
    # What a run actually evaluated, as recorded at run time, in the same caption style as "Run environment".
    if not isinstance(provenance, dict):
        st.caption("Run details: not recorded (this run was made before run details were saved)")
        return

    model = provenance.get("model") or {}
    modelSpec = model.get("spec") or {}
    torchvisionWeights = model.get("torchvisionWeights")
    if torchvisionWeights:
        weightParts = [
            f"torchvision {torchvisionWeights.get('architecture')}",
            str(torchvisionWeights.get("weights")),
            str(torchvisionWeights.get("url")),
        ]
    else:
        weightParts = [
            f"builder {modelSpec.get('builder')}",
            str(modelSpec.get("checkpoint")),
            f"SHA-256 {model.get('checkpointSha256') or 'not recorded'}",
        ]
    weightParts.append(f"{modelSpec.get('num_classes')} classes")

    datasetSpec = (provenance.get("dataset") or {}).get("spec") or {}
    datasetSource = "provided locally" if datasetSpec.get("source") == "local" else "downloaded"

    preprocessing = provenance.get("preprocessing") or {}
    normalization = preprocessing.get("normalization")
    preprocessingParts = [
        formatTransformSteps(preprocessing.get("transform") or "not recorded"),
        f"input {tuple(preprocessing.get('inputShape') or [])}",
        f"normalization mean {normalization['mean']}, std {normalization['std']}"
        if normalization
        else "no normalization (raw [0, 1] pixels)",
    ]

    software = provenance.get("software") or {}
    hardware = provenance.get("hardware") or {}
    hardwareParts = [hardware.get("gpu") or hardware.get("device") or "unknown device"]
    if hardware.get("cuda"):
        hardwareParts.append(f"CUDA {hardware['cuda']}")
    if hardware.get("platform"):
        hardwareParts.append(hardware["platform"])

    lines = [
        "Model weights: " + " · ".join(weightParts),
        f"Dataset: {datasetSource} · {datasetSpec.get('classes')} classes · {datasetSpec.get('count', 0):,} images",
        "Preprocessing: " + " · ".join(preprocessingParts),
        "Software: " + " · ".join(f"{name} {version}" for name, version in software.items() if version),
        "Hardware: " + " · ".join(hardwareParts),
        f"features.json SHA-256: {provenance.get('featuresJsonSha256') or 'not recorded'}",
    ]
    # Captions render Markdown: escape it so names like small_resnet18_no_maxpool show as plain text,
    # and join with Markdown line breaks so each detail sits on its own line under "Run environment".
    st.caption("  \n".join(escapeMarkdown(line) for line in lines))


def displayStatisticalTests(results):
    # Render confidence intervals and McNemar tests for eligible attacks as an expandable section.
    attacks = results.get("attacks", []) if isinstance(results, dict) else []
    if not attacks:
        return

    with st.expander("Statistical Significance Tests", expanded=False):
        summary = statistics.buildStatisticalTestSummary(results)
        if summary is None:
            st.info("Statistical tests need per-sample results. Click Run Attacks again to generate them.")
            return

        if summary["skippedCount"] > 0:
            st.caption(f"{summary['skippedCount']} attack(s) excluded: no per-sample results available.")

        # Section 1: Wilson confidence intervals for the headline proportions.
        st.markdown(f"**{statistics.CONFIDENCE_LEVEL:.0%} Confidence Intervals (Wilson)**")
        intervalRows = [
            {
                "Metric": "Baseline (Clean) Accuracy",
                "Estimate": f"{summary['baselineCleanAccuracy'] * 100:.1f}%",
                "95% CI": formatStatInterval(summary["baselineCleanAccuracyInterval"]),
                "Samples": summary["baselineSampleCount"],
            }
        ]
        for intervalInfo in summary["confidenceIntervals"]:
            attackEntry = intervalInfo["attack"]
            label = formatAttackStatLabel(attackEntry)
            intervalRows.append(
                {
                    "Metric": f"{label} — Robust Accuracy",
                    "Estimate": f"{attackEntry['robustAccuracy'] * 100:.1f}%",
                    "95% CI": formatStatInterval(intervalInfo["robustAccuracyInterval"]),
                    "Samples": attackEntry["total"],
                }
            )
            intervalRows.append(
                {
                    "Metric": f"{label} — Attack Success Rate",
                    "Estimate": f"{attackEntry['attackSuccess'] * 100:.1f}%",
                    "95% CI": formatStatInterval(intervalInfo["attackSuccessInterval"]),
                    "Samples": attackEntry["cleanCorrect"],
                }
            )
        st.table(intervalRows)
        st.caption(
            "Attack success rate intervals are computed over the samples the model classified correctly before the attack."
        )

        # Section 2: McNemar test of clean vs adversarial accuracy per attack.
        st.markdown("**McNemar Test: Clean vs Adversarial Accuracy**")
        cleanVsAdvRows = []
        for testInfo in summary["cleanVsAdversarial"]:
            cleanVsAdvRows.append(
                {
                    "Attack": formatAttackStatLabel(testInfo["attack"]),
                    "Correct → Wrong": testInfo["degraded"],
                    "Wrong → Correct": testInfo["improved"],
                    "p-value": formatStatPValue(testInfo["pValue"]),
                    f"Result (α = {statistics.SIGNIFICANCE_LEVEL})": (
                        "Significant" if testInfo["pValue"] < statistics.SIGNIFICANCE_LEVEL else "Not significant"
                    ),
                }
            )
        st.table(cleanVsAdvRows)
        st.caption(
            "Exact two-sided McNemar test on paired predictions. A significant result means the attack "
            "changed the model's accuracy beyond what chance would explain."
        )

        # Section 3: pairwise attack-vs-attack comparison (requires at least two eligible attacks).
        if len(summary["eligibleAttacks"]) >= 2:
            st.markdown("**McNemar Test: Pairwise Attack Comparison**")
            if summary["pairwise"]:
                pairwiseRows = []
                for pairInfo in summary["pairwise"]:
                    firstLabel = formatAttackStatLabel(pairInfo["first"])
                    secondLabel = formatAttackStatLabel(pairInfo["second"])
                    strongerEntry = pairInfo["stronger"]
                    pairwiseRows.append(
                        {
                            "Comparison": f"{firstLabel} vs {secondLabel}",
                            "Only first attack correct": pairInfo["onlyFirstRight"],
                            "Only second attack correct": pairInfo["onlySecondRight"],
                            "p-value": formatStatPValue(pairInfo["pValue"]),
                            "p-value (Holm-adjusted)": formatStatPValue(pairInfo["adjustedPValue"]),
                            "Stronger attack": (
                                formatAttackStatLabel(strongerEntry) if strongerEntry else "No significant difference"
                            ),
                        }
                    )
                st.table(pairwiseRows)
                st.caption(
                    "Compares adversarial correctness of two attacks on the same samples. Holm-adjusted "
                    "p-values account for multiple comparisons."
                )
            else:
                st.caption("Pairwise comparison skipped: attacks were evaluated on different sample counts.")
