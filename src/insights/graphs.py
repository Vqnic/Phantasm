import numpy as np
import streamlit as st
import plotly.graph_objects as go


def _heatColors(intensity):
    # Maps change intensity in [0, 1] to the "hot" ramp: black -> dark red -> red -> orange -> yellow -> white.
    ramp = np.asarray(intensity)[..., None] * 3.0 - np.array([0.0, 1.0, 2.0])
    return np.clip(ramp, 0.0, 1.0)


def buildPerturbationOverlay(originalImage, adversarialImage, opacity=0.5):
    # Tints the adversarial image with a black (no change) to white (largest change) map of the per-pixel attack change.
    # Both images are HxWx3 float arrays in [0, 1]; the strongest change in the image is scaled to full white.
    change = np.abs(adversarialImage - originalImage).sum(axis=2)
    peak = change.max()
    intensity = change / peak if peak > 0 else change
    return np.clip((1.0 - opacity) * adversarialImage + opacity * _heatColors(intensity), 0.0, 1.0)


def buildHeatmapScaleHtml():
    # Small fixed-height colour bar (0 = no change, 1 = the strongest change in the image) matching the overlay colours.
    stops = ", ".join(
        "rgb({},{},{}) {:.0f}%".format(*(_heatColors(level) * 255).round().astype(int), level * 100)
        for level in np.linspace(0.0, 1.0, 25)
    )
    return (
        '<div style="height:24px;margin-bottom:16px;display:flex;align-items:center;gap:4px;font-size:11px;opacity:0.8">'
        "<span>0</span>"
        f'<div style="flex:1;height:8px;border-radius:4px;border:1px solid rgba(128,128,128,0.5);background:linear-gradient(to right, {stops})"></div>'
        "<span>1</span></div>"
    )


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
    
    with st.expander("Classification Breakdown", expanded=False):
        # Display donut charts
        st.plotly_chart(buildDonutFigure(results), use_container_width=True, config={"displayModeBar": False})
        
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

        # Third graph: average probability the model assigns to the true class, before and after each attack
        if all("advTrueConfidence" in a for a in attacks):
            trueConfidences = [attacks[0]["cleanTrueConfidence"]] + [a["advTrueConfidence"] for a in attacks]
            confidenceFig = go.Figure(
                go.Bar(
                    x=["Clean"] + attackLabels,
                    y=trueConfidences,
                    marker_color=bar_colors,
                    text=[f"{value * 100:.1f}%" for value in trueConfidences],
                    textposition="outside",
                )
            )
            confidenceFig.update_layout(
                title="Average Confidence in the True Class",
                yaxis=dict(title="Average Confidence", range=[0, 1.1], tickformat=".0%"),
                xaxis=dict(title="Attack")
            )
            st.plotly_chart(confidenceFig, use_container_width=True)
        else:
            st.info("Click Run Attacks again to see the average confidence chart.")


def displayAttackExecutionTimes(results):
    timingEntries = results.get("attackTimings", {}) if isinstance(results, dict) else {}
    timingSummary = results.get("timingSummary", {}) if isinstance(results, dict) else {}
    if not isinstance(timingEntries, dict) or not timingEntries:
        return

    with st.expander("Execution Time Breakdown", expanded=False):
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
