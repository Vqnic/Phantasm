import copy
import sqlite3
import time

import numpy as np
import streamlit as st

import torch
import plotly.graph_objects as go
from PIL import Image

import src.storageManager as storageManager
from src.resources import catalog, datasets
from src.insights import graphs
from src.insights import statistics
from src.jobs.jobStore import ActiveJobExistsError, InvalidJobStateError, JobNotFoundError, JobStore
from src.jobs.workerLock import isWorkerRunning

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
    st.session_state.configManager = storageManager.StorageManager()

attackConfig = st.session_state.configManager
jobStore = JobStore(attackConfig.workspacePath)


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


def loadRunSnapshotIntoSession(snapshot=None):
    # Sync session results with a run snapshot; defaults to the project's latest committed run.
    if snapshot is None:
        snapshot = attackConfig.loadLatestRun() if attackConfig.projectName else None
        st.session_state.pop("viewingSnapshot", None)
    if isinstance(snapshot, dict):
        st.session_state.attackResults = snapshot.get("results")
        st.session_state.retainedAttackImages = snapshot.get("retainedImages")
        st.session_state.runCreatedAt = snapshot.get("createdAt")
    else:
        st.session_state.pop("attackResults", None)
        st.session_state.pop("retainedAttackImages", None)
        st.session_state.pop("runCreatedAt", None)


# Restore the current project's last run whenever this session sees a different project
# (covers app start, project creation, deletion, and switching).
if st.session_state.get("resultsProjectName") != attackConfig.projectName:
    loadRunSnapshotIntoSession()
    st.session_state.resultsProjectName = attackConfig.projectName


def jobSignature(job):
    return (attackConfig.projectName, job["id"], job["status"], job["runId"], job["cancelRequested"]) if job else (attackConfig.projectName,)


currentJob = jobStore.latest(attackConfig.projectName) if attackConfig.projectName else None
signature = jobSignature(currentJob)
if st.session_state.get("observedJob") != signature:
    if currentJob and currentJob["status"] == "completed" and not st.session_state.get("viewingSnapshot"):
        loadRunSnapshotIntoSession()
    st.session_state.observedJob = signature
st.session_state.attacks_running = bool(currentJob and currentJob["status"] in ("queued", "running"))


@st.fragment(run_every=1)
def displayJobStatus():
    job = jobStore.latest(attackConfig.projectName) if attackConfig.projectName else None
    if jobSignature(job) != st.session_state.get("observedJob"):
        st.rerun()
    if not job or st.session_state.get("viewingSnapshot"):
        return
    if job["status"] in ("queued", "running"):
        if not isWorkerRunning(attackConfig.workspacePath):
            st.warning("The worker is not running. Start the app with python -m src.main to resume queued jobs.")
        if job["cancelRequested"]:
            st.info("Stopping attacks. Model and dataset preparation may need to finish first.")
        else:
            st.info(f"{job['status'].capitalize()}: {job['message']}")
        if job["fraction"] is not None:
            st.progress(job["fraction"])
    elif job["status"] == "cancelled":
        st.info("Run cancelled. Previous results were preserved.")
    elif job["status"] == "failed":
        st.error(f"Run failed: {job['error']}")
    elif job["status"] == "completed":
        st.success("Run completed.")


def getAttackReviewAvailability(attackInfo):
    attackResults = st.session_state.get("attackResults")
    if not isinstance(attackResults, dict):
        return False, None, "Run attacks first."

    attackID = attackInfo.get("attackID")
    resultEntry = attackConfig.findAttackResultById(attackResults, attackID)
    if resultEntry is None:
        return False, None, "This attack has not completed in the latest run."

    expectedSignature = attackConfig.createAttackSignature(attackInfo)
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


def formatAttackStatLabel(attackEntry):
    label = attackEntry.get("displayName") or f"{attackEntry.get('attackLib', '')} {attackEntry.get('attackName', '')}"
    return str(label).replace("<br>", " ").strip()


def formatStatInterval(interval):
    if interval is None:
        return "N/A"
    return f"[{interval[0] * 100:.1f}%, {interval[1] * 100:.1f}%]"


def formatStatPValue(pValue):
    if pValue < 0.0001:
        return "< 0.0001"
    return f"{pValue:.4f}"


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


@st.dialog("Save snapshot")
def saveSnapshotDialog(runId):
    with st.form("save_snapshot_form", border=False):
        snapshotName = st.text_input("Snapshot name", key="snapshot_name_input")
        submitted = st.form_submit_button("Save Snapshot")
    if submitted:
        try:
            if attackConfig.getLatestRunId() != runId:
                raise ValueError("The latest run changed. Close this dialog and try again.")
            attackConfig.archiveLatestRun(snapshotName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.toast(f":green[Snapshot '{snapshotName.strip()}' saved.]", icon="📌")
            st.rerun()
    if st.button("Cancel", key="cancel_save_snapshot"):
        st.rerun()


@st.dialog("Clone snapshot")
def cloneSnapshotDialog(runId):
    with st.form("clone_snapshot_form", clear_on_submit=True):
        draftName = st.text_input("New project name", key="clone_draft_name")
        submitted = st.form_submit_button("Clone Snapshot")
    if submitted:
        try:
            attackConfig.cloneSnapshot(runId, draftName)
        except (OSError, ValueError, TypeError) as error:
            st.error(str(error))
        else:
            st.session_state.pending_project = draftName
            st.session_state.reset_snapshot_selection = True
            st.session_state.pop("viewingSnapshot", None)
            st.rerun()
    if st.button("Cancel", key="cancel_clone_snapshot"):
        st.rerun()


@st.dialog("Delete snapshot?")
def deleteSnapshotDialog(runId, snapshotName):
    st.warning(f"Delete saved snapshot **{snapshotName}**? This cannot be undone.")
    confirm, cancel = st.columns(2)
    if confirm.button(":red[Delete Snapshot]", key="confirm_delete_snapshot"):
        try:
            attackConfig.deleteArchivedRun(runId)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            loadRunSnapshotIntoSession()
            st.session_state.reset_snapshot_selection = True
            st.rerun()
    if cancel.button("Cancel", key="cancel_delete_snapshot"):
        st.rerun()


@st.dialog("Cancel attacks?")
def cancelAttacksDialog(jobId):
    st.warning("Cancel this run? Previous results will be preserved. Model and dataset preparation may need to finish first.")
    confirm, keep = st.columns(2)
    if confirm.button(":red[Cancel Attacks]", key="confirm_cancel_attacks"):
        try:
            jobStore.requestCancel(jobId)
        except (InvalidJobStateError, JobNotFoundError, OSError, sqlite3.Error) as error:
            st.error(str(error))
        else:
            st.rerun()
    if keep.button("Keep Running", key="keep_attacks_running"):
        st.rerun()


def displaySavedSnapshots():
    if not attackConfig.projectName:
        st.caption("Select a project to manage snapshots.")
        return

    archivedRuns = attackConfig.listArchivedRuns()
    latestRunId = attackConfig.getLatestRunId()
    snapshotsById = {entry["runId"]: entry for entry in archivedRuns}
    if st.session_state.pop("reset_snapshot_selection", False):
        st.session_state.snapshot_selection = ""
    if st.session_state.get("snapshot_selection", "") not in [""] + list(snapshotsById):
        st.session_state.snapshot_selection = ""
    with st.container(border=False):
        selected = st.selectbox(
            "View snapshot",
            options=[""] + list(snapshotsById),
            format_func=lambda value: (
                f"{snapshotsById[value]['archiveName']} ({snapshotsById[value]['createdAt']})"
                if value else "Current project"
            ),
            key="snapshot_selection",
            disabled=st.session_state.get("attacks_running", False),
        )
        current = st.session_state.get("viewingSnapshot") or {}
        if selected and current.get("runId") != selected:
            snapshot = attackConfig.loadRun(selected)
            if not snapshot or not snapshot.get("archived") or not isinstance(snapshot.get("config"), dict):
                st.error("This snapshot could not be loaded.")
            else:
                loadRunSnapshotIntoSession(snapshot)
                st.session_state.viewingSnapshot = {
                    "runId": selected,
                    "name": snapshot["archiveName"],
                    "config": snapshot["config"],
                }
        elif not selected and current:
            loadRunSnapshotIntoSession()

        if selected and (st.session_state.get("viewingSnapshot") or {}).get("runId") == selected:
            st.caption("Snapshots are read-only. Clone one to edit its configuration.")
            clone, delete = st.columns(2)
            if clone.button("Clone Snapshot", key=f"clone_snapshot_{selected}", use_container_width=True):
                cloneSnapshotDialog(selected)
            if delete.button(":red[Delete Snapshot]", key=f"delete_snapshot_{selected}", use_container_width=True):
                deleteSnapshotDialog(selected, snapshotsById[selected]["archiveName"])

        if latestRunId is not None and not selected:
            if st.button("Save Snapshot", key="save_snapshot", use_container_width=True):
                saveSnapshotDialog(latestRunId)
        elif not selected:
            st.caption("Run attacks in this project to create a snapshot.")

        if not archivedRuns:
            st.caption("No saved snapshots yet.")


def applySeedInput(key):
    try:
        seed = int(st.session_state[key])
        if not 0 <= seed <= 2**31 - 1:
            raise ValueError("Seed must be between 0 and 2147483647")
        attackConfig.setSeed(seed)
    except (ValueError, OSError) as error:
        st.session_state["seedInputError"] = str(error)
    else:
        st.session_state.pop("seedInputError", None)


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
            st.session_state.reset_snapshot_selection = True
            st.rerun()


@st.dialog("Delete project?")
def confirmDeleteProject(projectName):
    st.warning(f"Delete project **{projectName}**? Saved snapshots are not deleted. This cannot be undone.")
    confirm, cancel = st.columns(2)
    if confirm.button(":red[Delete project]", key="confirm_delete_project"):
        try:
            attackConfig.deleteProject(projectName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.pending_project = attackConfig.projectName
            st.session_state.reset_snapshot_selection = True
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
            st.image(originalImageToDisplay, use_container_width=True)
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
                use_container_width=True,
            )
            if showHeatmap:
                scaleColumn.markdown(graphs.buildHeatmapScaleHtml(), unsafe_allow_html=True)

    selectedExport = attackConfig.generateSelectedPairZip(attackInfo, selectedPair, datasetClassNames)
    if selectedExport is None:
        st.warning("Selected sample cannot be exported because image data is unavailable.")
        return
    zipBytes, selectedFilename = selectedExport
    safeAttackName = storageManager.sanitizeFileComponent(attackInfo.get("attackName", "attack"))
    displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
    safeDisplayName = storageManager.sanitizeFileComponent(displayName)

    # Add download buttons to left column
    with col_left:
        st.markdown("**Downloads**")
        st.download_button(
            "Download Selected Pair",
            data=zipBytes,
            file_name=selectedFilename,
            mime="application/zip",
            key=f"download_pair_{attackInfo.get('attackID')}_{datasetIndex}",
            use_container_width=True,
        )
        
        # Export all images button with caching
        cacheKey = f"export_all_zip_{attackInfo.get('attackID')}"
        if cacheKey not in st.session_state:
            allImagesZipBytes = attackConfig.generateAttackImagesZip(attackInfo, reviewData, datasetClassNames)
            st.session_state[cacheKey] = allImagesZipBytes
        else:
            allImagesZipBytes = st.session_state[cacheKey]
        
        if allImagesZipBytes is not None and len(allImagesZipBytes) > 0:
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
            libraryOptions = ("FGSM", "PGD", "L2FGM", "L2PGD", "BIM") # Attacks offered by cleverhans
        #case "AutoAttack":
        #    libraryOptions = ("example attack", "example attack") # Attacks offered by autoattack
        case "Foolbox":
            libraryOptions = ("FGSM", "PGD", "LinfDeepFool", "L2PGD", "BoundaryAttack") # Attacks offered by foolbox
        case "ART":
            libraryOptions = ("FGSM", "PGD", "APGD", "SquareAttack", "CarliniL2", "DeepFool") # Attacks offered by ART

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
            help="Start from a random point inside the epsilon ball. Turn off for deterministic results. Note: If a project seed is set, this will be deterministic (not truly random)."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
            "randomStart": bool(randomStart),
        })
    elif attackName == "LinfDeepFool":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L-inf perturbation budget used by Foolbox LinfDeepFool."
        )
        steps = st.number_input(
            "Steps",
            min_value=1,
            max_value=1000,
            value=50,
            step=1,
            help="Maximum number of DeepFool refinement steps."
        )
        candidates = st.number_input(
            "Candidates",
            min_value=1,
            max_value=1000,
            value=10,
            step=1,
            help="Number of candidate classes considered per step."
        )
        overshoot = st.number_input(
            "Overshoot",
            min_value=0.0,
            max_value=1.0,
            value=0.02,
            step=0.001,
            format="%.4f",
            help="DeepFool overshoot factor."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "steps": int(steps),
            "candidates": int(candidates),
            "overshoot": float(overshoot),
        })
    elif attackName == "L2PGD":
        epsilon = st.number_input(
            "Epsilon (L2 Budget)",
            min_value=0.0001,
            max_value=10.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L2 perturbation budget for Foolbox L2 PGD."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.4f",
            help="Absolute L2 step size used in each iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=40,
            step=1,
            help="Number of L2 PGD optimization steps."
        )
        randomStart = st.toggle(
            "Random Start",
            value=True,
            help="Start from a random point inside the L2 ball. If a project seed is set, this will be deterministic (not truly random)."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
            "randomStart": bool(randomStart),
        })
    elif attackName == "L2FGM":
        epsilon = st.number_input(
            "Epsilon (L2 Budget)",
            min_value=0.0001,
            max_value=10.0,
            value=1.0,
            step=0.001,
            format="%.4f",
            help="L2 perturbation budget for CleverHans L2 Fast Gradient Method."
        )
        attackParams["epsilon"] = float(epsilon)
    elif attackName == "BIM":
        epsilon = st.number_input(
            "Epsilon (L-inf Budget)",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L-infinity perturbation budget for Basic Iterative Method."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.005,
            step=0.001,
            format="%.4f",
            help="Step size used in each BIM iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=10,
            step=1,
            help="Number of BIM optimization steps (random init disabled)."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
        })
    elif attackName == "BoundaryAttack":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L-inf budget used when evaluating Boundary Attack outputs."
        )
        steps = st.number_input(
            "Steps",
            min_value=1,
            max_value=100000,
            value=50,
            step=1,
            help="Number of Boundary Attack optimization steps."
        )
        sphericalStep = st.number_input(
            "Spherical Step",
            min_value=0.000001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.6f",
            help="Step size for orthogonal boundary exploration."
        )
        sourceStep = st.number_input(
            "Source Step",
            min_value=0.000001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.6f",
            help="Step size toward the source sample."
        )
        sourceStepConvergence = st.number_input(
            "Source Step Convergence",
            min_value=0.000000001,
            max_value=0.01,
            value=0.0000001,
            step=0.0000001,
            format="%.9f",
            help="Convergence threshold for reducing source step."
        )
        stepAdaptation = st.number_input(
            "Step Adaptation",
            min_value=1.0,
            max_value=10.0,
            value=1.5,
            step=0.1,
            format="%.2f",
            help="Multiplicative adaptation factor for boundary/source steps."
        )
        initDirections = st.number_input(
            "Initialization Directions",
            min_value=1,
            max_value=10000,
            value=25,
            step=1,
            help="Directions sampled by blended-noise initialization attack."
        )
        initSteps = st.number_input(
            "Initialization Steps",
            min_value=1,
            max_value=10000,
            value=25,
            step=1,
            help="Binary/linear search steps used to find initial adversarials."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "steps": int(steps),
            "sphericalStep": float(sphericalStep),
            "sourceStep": float(sourceStep),
            "sourceStepConvergence": float(sourceStepConvergence),
            "stepAdaptation": float(stepAdaptation),
            "initDirections": int(initDirections),
            "initSteps": int(initSteps),
        })
    elif attackName == "APGD":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for Auto-PGD."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.4f",
            help="Step size used in each Auto-PGD iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=40,
            step=1,
            help="Number of Auto-PGD optimization steps."
        )
        randomStart = st.toggle(
            "Random Start",
            value=True,
            help="Use random initialization for Auto-PGD. If a project seed is set, this will be deterministic (not truly random)."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
            "randomStart": bool(randomStart),
        })
    elif attackName == "SquareAttack":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for Square Attack (L-inf)."
        )
        maxIterations = st.number_input(
            "Max Iterations",
            min_value=1,
            max_value=10000,
            value=100,
            step=1,
            help="Maximum number of optimization iterations."
        )
        pInit = st.number_input(
            "Initial p",
            min_value=0.0001,
            max_value=1.0,
            value=0.8,
            step=0.01,
            format="%.4f",
            help="Initial fraction of pixels to perturb."
        )
        restarts = st.number_input(
            "Restarts",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            help="Number of random restarts."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "maxIterations": int(maxIterations),
            "pInit": float(pInit),
            "restarts": int(restarts),
        })
    elif attackName == "CarliniL2":
        confidence = st.number_input(
            "Confidence",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1,
            format="%.2f",
            help="Confidence margin for the C&W L2 objective."
        )
        learningRate = st.number_input(
            "Learning Rate",
            min_value=0.00001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.5f",
            help="Optimizer learning rate for C&W L2."
        )
        maxIterations = st.number_input(
            "Max Iterations",
            min_value=1,
            max_value=10000,
            value=10,
            step=1,
            help="Maximum number of optimization iterations."
        )
        binarySearchSteps = st.number_input(
            "Binary Search Steps",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            help="Number of binary search steps for constant tuning."
        )
        initialConst = st.number_input(
            "Initial Constant",
            min_value=0.000001,
            max_value=100.0,
            value=0.01,
            step=0.001,
            format="%.6f",
            help="Initial trade-off constant for C&W L2 optimization."
        )
        attackParams.update({
            "confidence": float(confidence),
            "learningRate": float(learningRate),
            "maxIterations": int(maxIterations),
            "binarySearchSteps": int(binarySearchSteps),
            "initialConst": float(initialConst),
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
            st.rerun()

with st.sidebar:
    attacks_running = st.session_state.get("attacks_running", False)

    pendingProject = st.session_state.pop("pending_project", None)
    if pendingProject:
        st.session_state.selected_project = pendingProject

    projects = attackConfig.getProjects()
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
                loadRunSnapshotIntoSession()
                st.session_state.resultsProjectName = attackConfig.projectName
                st.session_state.reset_snapshot_selection = True
                st.rerun()
        else:
            st.info("Add a project to start configuring attacks.")

        if st.button("Create Project", key="open_add_project", use_container_width=True, disabled=attacks_running):
            addProjectDialog()
        if projects and st.button(":red[Delete Project]", key="delete_project", use_container_width=True, disabled=len(projects) <= 1 or attacks_running, help="At least one project must remain."):
            confirmDeleteProject(selectedProject)
        if attackConfig.projectName:
            st.caption("Changes are saved automatically.")
        with st.expander("Saved Snapshots", expanded=False):
            displaySavedSnapshots()

    st.divider()
    viewingSnapshot = st.session_state.get("viewingSnapshot")
    if viewingSnapshot:
        snapshotConfig = viewingSnapshot["config"]
        st.subheader("Snapshot settings (read-only)")
        st.write(f"Dataset: {snapshotConfig.get('dataset') or 'Not selected'}")
        st.write(f"Model: {snapshotConfig.get('model') or 'Not selected'}")
        st.write(f"Test size: {snapshotConfig.get('testSize') or 'Not selected'}")
        st.write(f"Seed: {snapshotConfig.get('seed') if snapshotConfig.get('seed') is not None else 'Disabled'}")
        attacks = snapshotConfig.get("attacks", [])
    else:
        st.subheader("Environment Settings")
        with st.expander("Random Seed", expanded=False):
            currentSeed = attackConfig.getSeed()
            seedEnabled = currentSeed is not None
            seedKey = f"seed_text_input_{attackConfig.projectName}"
            pendingSeed = st.session_state.pop("pendingSeedInput", None)
            if pendingSeed is not None:
                st.session_state[seedKey] = pendingSeed
            elif seedKey not in st.session_state:
                st.session_state[seedKey] = str(currentSeed) if currentSeed is not None else ""
        
            if currentSeed is not None:
                st.info(f"Seed :green[enabled] and locked to: {currentSeed}")
                if st.button("Disable Seed", key="disable_seed", use_container_width=True, disabled=attacks_running):
                    attackConfig.clearSeed()
                    st.session_state[seedKey] = ""
                    st.session_state.pop("seedInputError", None)
                    st.toast("Seed disabled", icon="🔓")
                    st.rerun()
            else:
                st.info("Seed :red[disabled] and randomization will vary each run")
                # Enable button on its own row
                if st.button("Enable Seed", key="enable_seed", use_container_width=True, disabled=attacks_running):
                    newSeed = attackConfig.generateRandomSeed()
                    st.session_state[seedKey] = str(newSeed)
                    st.session_state.pop("seedInputError", None)
                    st.toast(f"Seed enabled: {newSeed}", icon="✅")
                    st.rerun()
        
            # Text input for manual seed entry (disabled if seed not enabled)
            st.write("**Enter or randomize seed:**")
            seedInputCol, randomizeCol = st.columns([3, 1])
            with seedInputCol:
                st.text_input(
                    "Seed value",
                    disabled=not seedEnabled or attacks_running,
                    key=seedKey,
                    label_visibility="collapsed",   
                    placeholder="Specify a numerical seed here.",
                    on_change=applySeedInput,
                    args=(seedKey,),
                )
            with randomizeCol:
                if st.button("🎲", key="randomize_seed", use_container_width=True, disabled=not seedEnabled or attacks_running, help="Generate random seed"):
                    newSeed = attackConfig.generateRandomSeed()
                    st.session_state.pendingSeedInput = str(newSeed)
                    st.session_state.pop("seedInputError", None)
                    st.toast(f"Randomized to {newSeed}", icon="🎲")
                    st.rerun()
            if st.session_state.get("seedInputError"):
                st.error(st.session_state.seedInputError)

        datasetExpander = st.expander("Dataset", expanded=False)
        with datasetExpander:
            datasetNames = datasets.getDatasetNames()
            configuredDataset = attackConfig.config.get("dataset")
            selectedDataset = st.selectbox(
                "Select Dataset",
                options=datasetNames,
                index=datasetNames.index(configuredDataset) if configuredDataset in datasetNames else None,
                placeholder="Select a dataset",
                key=f"selected_dataset_{attackConfig.projectName}",
                disabled=attacks_running,
            )
            if selectedDataset is not None and selectedDataset != configuredDataset:
                attackConfig.setDataset(selectedDataset)
            if configuredDataset and configuredDataset not in datasetNames:
                st.warning(f"Saved dataset '{configuredDataset}' is unavailable. Select another dataset.")
            datasetSpec = catalog.getDatasetSpec(selectedDataset) if selectedDataset else None
            if datasetSpec:
                st.caption(
                    f"{datasetSpec.get('description', selectedDataset)} | "
                    f"Classes: {datasetSpec['classes']} | Images: {datasetSpec['count']:,}"
                )

        with st.expander("Model", expanded=False):
            selectedModelName = None
            if attackConfig.projectName and selectedDataset:
                modelNames = catalog.getModelNamesForDataset(selectedDataset)
                currentModel = attackConfig.config.get("model", "")
                if currentModel and currentModel not in modelNames and not attacks_running:
                    attackConfig.setModel("")
                    currentModel = ""
                if not modelNames:
                    st.warning(f"No models have weights for {selectedDataset}.")
                else:
                    selectedModelName = st.selectbox(
                        "Select Model",
                        options=modelNames,
                        index=modelNames.index(currentModel) if currentModel in modelNames else None,
                        placeholder="Select a model",
                        key=f"selected_model_{attackConfig.projectName}_{selectedDataset}",
                        disabled=attacks_running,
                    )
                    if selectedModelName:
                        if selectedModelName != currentModel:
                            attackConfig.setModel(selectedModelName)
                        selectedModelSpec = catalog.getModelSpec(selectedModelName, selectedDataset)
                        selectedNormalization = catalog.getNormalization(selectedModelSpec)
                        normalizationText = (
                            f"mean {selectedNormalization['mean']}, std {selectedNormalization['std']}"
                            if selectedNormalization
                            else "none (raw [0, 1] pixels)"
                        )
                        st.caption(
                            f"{catalog.getModelDescription(selectedModelName)} (weights for {selectedDataset})\n\n"
                            f"Input shape: {tuple(selectedModelSpec['input_shape'])} | "
                            f"Classes: {selectedModelSpec['num_classes']} | Normalization: {normalizationText}"
                        )

            else:
                st.info("Select a project and dataset before choosing a model.")

        with datasetExpander:
            modelForDataset = selectedModelName or ""
            compatibilityProblem = (
                catalog.checkCompatibility(modelForDataset, selectedDataset) if modelForDataset else None
            )
            if compatibilityProblem:
                st.warning(compatibilityProblem)
            elif modelForDataset:
                st.warning(f"Images size will be "
                    f"{tuple(catalog.getModelSpec(modelForDataset, selectedDataset)['input_shape'])} "
                    f"to ensure compatibility between {selectedDataset} and {modelForDataset}.")

            testSizeOption = st.radio(
                "Test Size",
                options=["Quick Test - 100 images", "Full Test - All images"],
                index=1 if attackConfig.config.get("testSize") == "Full Test - All images" else 0,
                key=f"dataset_test_size_{attackConfig.projectName}",
                disabled=attacks_running,
            )
            if testSizeOption != attackConfig.config.get("testSize"):
                attackConfig.setTestSize(testSizeOption)

        attacks = attackConfig.getAttacks()

st.title("Attack List")

if not viewingSnapshot:
    col1, col2 = st.columns([0.5, 0.5])

    with col1:
        if attackConfig.projectName and st.button("Add Attack", use_container_width=True, key="add_attack_btn", disabled=st.session_state.get("attacks_running", False)):
            addAttack()
    with col2:
        if st.session_state.attacks_running:
            if st.button(
                ":red[Cancel Attacks]", key="cancel_attacks_btn", use_container_width=True,
                disabled=currentJob["cancelRequested"],
            ):
                cancelAttacksDialog(currentJob["id"])
        elif attacks and st.button(":blue[Run Attacks]", use_container_width=True, key="run_attacks_btn"):
            if not attackConfig.projectName:
                st.toast(":red[Select a project first.]", icon="⚠️")
            elif not attackConfig.config.get("dataset"):
                st.toast(":red[Select a dataset first.]", icon="⚠️")
            elif not attackConfig.config.get("model"):
                st.toast(":red[Select a model first.]", icon="⚠️")
            elif catalog.checkCompatibility(
                attackConfig.config["model"], attackConfig.config["dataset"]
            ):
                st.error(catalog.checkCompatibility(attackConfig.config["model"], attackConfig.config["dataset"]))
            elif not isWorkerRunning(attackConfig.workspacePath):
                st.error("The worker is not running. Start the app with `python -m src.main`.")
            else:
                try:
                    runConfig = copy.deepcopy(attackConfig.config)
                    def validateRunConfig():
                        if attackConfig.loadConfig() != runConfig:
                            raise ValueError("This project changed in another session. Reload it before running.")

                    jobStore.submit(attackConfig.projectName, {
                        "runConfig": runConfig,
                        "submittedPerf": time.perf_counter(),
                    }, validate=validateRunConfig)
                except (ActiveJobExistsError, OSError, ValueError) as error:
                    st.error(str(error))
                else:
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
            
            columns = [st.container()] if viewingSnapshot else st.columns([2, 0.5], gap="small")
            
            with columns[0]:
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
                
            
            if not viewingSnapshot:
                with columns[1]:
                    if st.button(
                        ":red[Delete Attack]",
                        key=f"delete_{attackInfo['attackID']}",
                        use_container_width=True,
                        disabled=st.session_state.get("attacks_running", False),
                    ):
                        attackConfig.deleteAttack(attackInfo["attackID"])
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
displayJobStatus()

# Results will go here and some nice graphs :)
results = st.session_state.get("attackResults")

if results:
    viewingSnapshot = st.session_state.get("viewingSnapshot")
    if viewingSnapshot:
        st.info(f"Viewing saved snapshot: **{viewingSnapshot.get('name')}**")

    runContext = results.get("evaluationContext", {}) or {}
    contextParts = [str(part) for part in (runContext.get("datasetName"), runContext.get("model")) if part]
    datasetCount = runContext.get("datasetCount")
    if isinstance(datasetCount, int) and datasetCount > 0:
        contextParts.append(f"{datasetCount} images")
    runCreatedAt = st.session_state.get("runCreatedAt")
    if isinstance(runCreatedAt, str) and runCreatedAt:
        contextParts.append(f"Completed: {runCreatedAt} (local time)")
    if contextParts:
        st.caption("Run environment: " + " · ".join(contextParts))

    graphs.displayResults(results)
    displayStatisticalTests(results)
    graphs.displayAttackExecutionTimes(results)
