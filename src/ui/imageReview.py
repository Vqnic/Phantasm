"""Reviewing and exporting the image pairs an attack generated."""
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.insights import graphs
from src.ui import exportTasks, state


def getAttackReviewAvailability(attackInfo):
    attackResults = st.session_state.get("attackResults")
    if not isinstance(attackResults, dict):
        return False, None, "Run attacks first."

    attackID = attackInfo.get("attackID")
    resultEntry = state.getProject().findAttackResultById(attackResults, attackID)
    if resultEntry is None:
        return False, None, "This attack has not completed in the latest run."

    expectedSignature = state.getProject().createAttackSignature(attackInfo)
    if resultEntry.get("attackSignature") != expectedSignature:
        return False, None, "This attack configuration changed. Run attacks again."

    if resultEntry.get("total", 0) <= 0:
        return False, None, "This attack did not complete successfully."

    retainedImages = st.session_state.get("retainedAttackImages")
    if not isinstance(retainedImages, dict):
        return False, resultEntry, "No reviewable images are available for this attack yet."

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


def reviewGeneratedImagesDialog(attackInfo, reviewData=None):
    retainedPairs = []
    if isinstance(reviewData, dict):
        retainedPairs = reviewData.get("pairs", [])

    if not isinstance(retainedPairs, list) or len(retainedPairs) == 0:
        st.info("No retained image pairs are available for this attack yet.")
        return

    # Prefer the class names recorded with the snapshot so restored/archived runs label correctly.
    retainedImages = st.session_state.get("retainedAttackImages")
    snapshotClassNames = retainedImages.get("datasetClassNames") if isinstance(retainedImages, dict) else None
    datasetClassNames = snapshotClassNames or st.session_state.get("loadedDatasetClassNames") or []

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
            st.image(originalImageToDisplay, width="stretch")
            st.caption(f"**Original Image From Dataset**")
            st.caption(f"Ground Truth: \n{className(groundTruth)}")
            cleanMatchColor = ":green" if cleanPrediction == groundTruth else ":red"
            st.caption(f"Clean Prediction {cleanMatchColor}[\n{className(cleanPrediction)} - {selectedPair['cleanConfidence']:.1%} confidence ]")
        
        with img_col2:
            adversarialImageSlot = st.empty()
            st.caption(f"**Image After Applying Attack**")
            advMatchColor = ":green" if adversarialPrediction == groundTruth else ":red"
            st.caption(f"Adversarial Prediction {advMatchColor}[\n{className(adversarialPrediction)} - {selectedPair['adversarialConfidence']:.1%} confidence]")
            toggleColumn, scaleColumn = st.columns([1, 1], vertical_alignment="center")
            with toggleColumn:
                showHeatmap = st.toggle(
                    "Show attack heatmap",
                    key=f"heatmap_{attackInfo.get('attackID')}_{datasetIndex}",
                    help="Overlays where the attack changed the image. Brighter areas changed more.",
                )
            adversarialImageSlot.image(
                graphs.buildPerturbationOverlay(originalImageToDisplay, adversarialImageToDisplay)
                if showHeatmap
                else adversarialImageToDisplay,
                width="stretch",
            )
            if showHeatmap:
                scaleColumn.markdown(graphs.buildHeatmapScaleHtml(), unsafe_allow_html=True)

    selectedExport = state.getProject().generateSelectedPairZip(attackInfo, selectedPair, datasetClassNames)
    if selectedExport is None:
        st.warning("Selected sample cannot be exported because image data is unavailable.")
        return
    zipBytes, selectedFilename = selectedExport

    # Add download buttons to left column
    with col_left:
        st.markdown("**Downloads**")
        st.download_button(
            "Download Selected Pair",
            data=zipBytes,
            file_name=selectedFilename,
            mime="application/zip",
            key=f"download_pair_{attackInfo.get('attackID')}_{datasetIndex}",
            width="stretch",
        )
        
        renderExportAllImages(attackInfo, reviewData, datasetClassNames)


def renderExportAllImages(attackInfo, reviewData, datasetClassNames):
    # All of an attack's images can run to gigabytes, so they are zipped only when asked for, straight to a file
    # in this run's folder, in the background so the export carries on while the user moves around the app.
    runId = st.session_state.get("runId")
    if not runId:
        return
    project = state.getProject()
    exportKey = exportTasks.exportKey(runId, attackInfo.get("attackID"))
    status = exportTasks.getStatus(exportKey)
    if status and status["running"]:
        # Its progress is shown in the bar at the bottom, which redraws the page when the export finishes.
        st.button(
            "Exporting All Images…", key=f"export_all_{exportKey}", width="stretch", disabled=True,
            help="Progress is shown in the bar at the bottom of the page.",
        )
        return
    if status and status["error"]:
        st.warning(f"Export failed: {status['error']}")

    exportPath = project.getAttackImagesExportPath(runId, attackInfo)
    if exportPath:
        st.caption(f"All images saved to:  \n`{exportPath}`")
        return
    if st.button(
        "Export All Images",
        key=f"export_all_{exportKey}",
        width="stretch",
        help="Saves every image pair from this attack, with labels and predictions, as a zip in this run's folder.",
    ):
        displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
        exportTasks.start(
            exportKey,
            lambda progress: project.exportAttackImagesZip(
                runId, attackInfo, reviewData, datasetClassNames, progressCallback=progress
            ),
            label=displayName,
        )
        st.rerun()  # redraw the page so the bottom bar shows the export
