import numpy as np
import streamlit as st
import plotly.graph_objects as go

# One colour per attack, in order, shared by the charts so an attack keeps its colour across them.
ATTACK_COLORS = [
    "#ef4444",  # Bright Red
    "#45B7D1",  # Bright Blue
    "#FFA07A",  # Light Salmon
    "#F7DC6F",  # Bright Yellow
    "#BB8FCE",  # Bright Purple
    "#A8E6CF",  # Light Green
]
FAILED_ATTACK_COLOR = "#6b7280"  # Grey
CLEAN_COLOR = "#22c55e"  # Green

# Chart sizing: room for the axes plus a fixed width per bar (or donut), so a run with few attacks gets narrow
# charts that sit side by side, and a run with many attacks gets full-width charts.
CHART_AXIS_WIDTH = 160
CHART_WIDTH_PER_BAR = 100
MIN_CHART_WIDTH = 440  # wide enough for the longest chart title
FULL_WIDTH_FROM = 1000  # a chart at least this wide simply fills the page


def chartWidth(barCount):
    # Pixel width for a chart with barCount bars, or "stretch" once it would be about page-wide anyway.
    width = max(MIN_CHART_WIDTH, CHART_AXIS_WIDTH + CHART_WIDTH_PER_BAR * barCount)
    return "stretch" if width >= FULL_WIDTH_FROM else width


def displayChartsInRows(charts):
    # charts: (figure, barCount, plotly config or None) in display order. Narrow charts share wrapping rows
    # (side by side while they fit); a full-width chart gets a line to itself, so order is kept either way.
    row = []
    for figure, barCount, config in charts + [(None, None, None)]:
        width = chartWidth(barCount) if figure is not None else None
        if figure is not None and width != "stretch":
            row.append((figure, width, config))
            continue
        if row:
            with st.container(horizontal=True, wrap=True, gap="medium"):
                for rowFigure, rowWidth, rowConfig in row:
                    st.plotly_chart(rowFigure, width=rowWidth, config=rowConfig)
            row = []
        if figure is not None:
            st.plotly_chart(figure, width="stretch", config=config)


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
    gap = 0.01
    # Share the full width between the donuts so they always fit, however many attacks there are.
    donut_width = (1.0 - gap * (num_donuts - 1)) / num_donuts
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
                domain=dict(x=[start, min(1.0, start + donut_width)], y=[0.2, 0.8]),  # min() absorbs float rounding
                textinfo="percent",
                textposition="inside",  # outside labels collide with the neighbouring donut
                showlegend=index == 0,
                hovertemplate="<b>%{label}</b><br>%{value} samples (%{percent})<extra></extra>",
            )
        )
        annotations.append(
            dict(text=title, x=start + donut_width / 2, y=0.05, showarrow=False, font=dict(size=11), xanchor="center", yanchor="top")
        )
    fig.update_layout(
        annotations=annotations,
        margin=dict(t=30, b=50, l=0, r=15),
        height=280,
        # Legend above the donuts so it doesn't take width from them in a narrow chart.
        legend=dict(orientation="h", x=0, y=1.12),
    )
    return fig

def buildBaselineBarFigure(title, yTitle, attackLabels, attackValues, attackColors, cleanValue):
    # Bar chart of a 0-1 value per attack. With several attacks the clean value is a dashed line across the chart;
    # with a single attack it stays a bar beside it. Returns the figure and its bar count.
    showAsLine = len(attackValues) > 1
    labels = attackLabels if showAsLine else ["Clean"] + attackLabels
    values = attackValues if showAsLine else [cleanValue] + attackValues
    colors = attackColors if showAsLine else [CLEAN_COLOR] + attackColors
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{value * 100:.1f}%" for value in values],
            textposition="outside",
        )
    )
    if showAsLine:
        fig.add_hline(
            y=cleanValue,
            line_dash="dash",
            line_color=CLEAN_COLOR,
            annotation_text=f"Clean Baseline ({cleanValue * 100:.1f}%)",
            annotation_position="top right",
            annotation_font_color=CLEAN_COLOR,
        )
    fig.update_layout(
        title=title,
        yaxis=dict(title=yTitle, range=[0, 1.1], tickformat=".0%"),
        xaxis=dict(title="Attack")
    )
    return fig, len(labels)


def displayResults(results):
    # The classification charts, each sized to its number of bars; narrow charts flow side by side.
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
        charts = [(buildDonutFigure(results), len(attacks) + 1, {"displayModeBar": False})]

        attackLabels = [a.get("displayName", f"{a['attackLib']}<br>{a['attackName']}") for a in attacks]
        attackColors = [ATTACK_COLORS[i % len(ATTACK_COLORS)] for i in range(len(attacks))]

        fig, barCount = buildBaselineBarFigure(
            "Accuracy Across Attacks", "Accuracy", attackLabels,
            [a["robustAccuracy"] for a in attacks], attackColors, cleanAccuracy,
        )
        charts.append((fig, barCount, None))

        # Second graph: successful adversarial samples (originally correct, now misclassified) per attack
        successCounts = [a["flipped"] for a in attacks]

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
        charts.append((countFig, len(attacks), None))

        # Third graph: average probability the model assigns to the true class, before and after each attack
        hasConfidence = all("advTrueConfidence" in a for a in attacks)
        if hasConfidence:
            confidenceFig, barCount = buildBaselineBarFigure(
                "Average Confidence in the True Class", "Average Confidence", attackLabels,
                [a["advTrueConfidence"] for a in attacks], attackColors, attacks[0]["cleanTrueConfidence"],
            )
            charts.append((confidenceFig, barCount, None))

        displayChartsInRows(charts)
        if not hasConfidence:
            st.info("Click Run Attacks again to see the average confidence chart.")


def displayAttackExecutionTimes(results):
    # How long each attack took to generate its adversarial examples, plus where the run's time went by stage.
    timingEntries = results.get("attackTimings", {}) if isinstance(results, dict) else {}
    if not isinstance(timingEntries, dict) or not timingEntries:
        return

    with st.expander("Execution Time Breakdown", expanded=False):
        # A chart only helps to compare attacks; a single attack's time is shown as text.
        if len(timingEntries) > 1:
            st.plotly_chart(buildAttackTimeFigure(timingEntries), width=chartWidth(len(timingEntries)))
        else:
            timingInfo = next(iter(timingEntries.values()))
            name = timingInfo.get("displayName") or f"{timingInfo.get('attackLib', '')} {timingInfo.get('attackName', '')}"
            elapsedSeconds = timingInfo.get("executionTimeSeconds")
            elapsedText = f"{elapsedSeconds:.2f} seconds" if isinstance(elapsedSeconds, (int, float)) else "not recorded"
            failedText = " (failed)" if timingInfo.get("status") != "completed" else ""
            st.markdown(f"**{name}** attack generation time: {elapsedText}{failedText}")
        displayProcessingStageTable(results.get("timingSummary", {}))


def buildAttackTimeFigure(timingEntries):
    # One bar per attack with its generation time in seconds; failed attacks are grey and labelled.
    names, seconds, labels, colors = [], [], [], []
    for index, timingInfo in enumerate(timingEntries.values()):
        elapsedSeconds = timingInfo.get("executionTimeSeconds")
        elapsedSeconds = float(elapsedSeconds) if isinstance(elapsedSeconds, (int, float)) else 0.0
        failed = timingInfo.get("status") != "completed"
        names.append(timingInfo.get("displayName") or f"{timingInfo.get('attackLib', '')} {timingInfo.get('attackName', '')}")
        seconds.append(elapsedSeconds)
        labels.append(f"{elapsedSeconds:.2f}s" + (" (failed)" if failed else ""))
        colors.append(FAILED_ATTACK_COLOR if failed else ATTACK_COLORS[index % len(ATTACK_COLORS)])

    fig = go.Figure(go.Bar(x=names, y=seconds, marker_color=colors, text=labels, textposition="outside"))
    fig.update_layout(
        title="Attack Generation Time",
        yaxis=dict(title="Seconds", range=[0, max(seconds) * 1.2 if max(seconds) > 0 else 1]),
        xaxis=dict(title="Attack"),
    )
    return fig


def displayProcessingStageTable(timingSummary):
    # Where the run's evaluation time went, by processing stage, as a share of the total.
    if not isinstance(timingSummary, dict):
        return
    evaluationComputeSeconds = timingSummary.get("evaluationComputeSeconds")
    detailedStageTimings = timingSummary.get("detailedStageTimings", {})
    unaccountedEvaluationOverheadSeconds = timingSummary.get("unaccountedEvaluationOverheadSeconds")
    if not (isinstance(evaluationComputeSeconds, (int, float)) and evaluationComputeSeconds > 0
            and isinstance(detailedStageTimings, dict)):
        return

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
