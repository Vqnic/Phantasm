"""The bar pinned to the bottom of every page: which project is open, the job's status, and Run or Cancel."""
import copy
import sqlite3

import streamlit as st

from src.jobs.jobStore import ActiveJobExistsError, InvalidJobStateError, JobNotFoundError
from src.jobs import workerLock
from src.resources import catalog
from src.ui import common, state


def render():
    # One compact row: what's open (left), the latest run's status, and the main action (right).
    project = state.getProject()
    with st.container(border=True, horizontal=True, vertical_alignment="center", gap="medium"):
        if not project.projectName:
            st.markdown("No project selected")
            common.pageLink("Projects", label="Open Projects", icon=":material/folder_open:")
            return

        viewing = state.getViewingSnapshot()
        if viewing:
            st.markdown(f"**{project.projectName}** · Viewing previous run **{viewing['name']}** (read-only)")
            st.space("stretch")
            st.button(
                "Back to current project", key="back_to_current_project",
                icon=":material/undo:", on_click=state.stopViewingSnapshot,
            )
            return

        st.markdown(describeRun(project))
        displayJobStatus()
        st.space("stretch")
        renderRunControls()


def describeRun(project):
    # "**project** · dataset · model · N attacks": what a run would use, so it's visible before clicking Run.
    attackCount = len(project.getAttacks())
    parts = [f"**{project.projectName}**", project.config.get("dataset"), project.config.get("model")]
    parts.append(f"{attackCount} attack{'s' if attackCount != 1 else ''}")
    return " · ".join(part for part in parts if part)


def renderRunControls():
    # The main action keeps its place: Run Attacks, or Cancel Attacks while a run is active.
    job = state.getCurrentJob()
    if state.isRunning():
        if not job["cancelRequested"]:
            if st.button(":red[Cancel Attacks]", key="cancel_attacks_btn", icon=":material/stop_circle:"):
                cancelAttacksDialog(job["id"])
        return

    if not state.getProject().getAttacks():
        st.caption("Add attacks on the Attacks page to run.")
        return
    blocker = getRunBlocker()
    if blocker:
        shortReason, fullReason = blocker
        st.caption(shortReason, help=fullReason)
    if st.button(
        ":blue[Run Attacks]", key="run_attacks_btn", icon=":material/play_arrow:",
        disabled=bool(blocker), help=blocker[1] if blocker else None,
    ):
        submitRun()


def getRunBlocker():
    # (short reason shown beside Run, full reason for its tooltip) when the run can't start, else None.
    config = state.getProject().config
    datasetName, modelName = config.get("dataset"), config.get("model")
    if not datasetName:
        return "Select a dataset", "Choose a dataset on the Environment page."
    localDatasetProblem = state.getDatasetProblem(datasetName)
    if localDatasetProblem:
        return f"{datasetName} files missing", localDatasetProblem
    if not modelName:
        return "Select a model", "Choose a model on the Environment page."
    compatibilityProblem = catalog.checkCompatibility(modelName, datasetName)
    if compatibilityProblem:
        return "Model and dataset don't match", compatibilityProblem
    # Called through the module so tests can patch src.jobs.workerLock.isWorkerRunning.
    if not workerLock.isWorkerRunning(state.getProject().workspacePath):
        return "Worker not running", "The worker is not running. Start the app with `python -m src.main`."
    return None


def submitRun():
    project = state.getProject()
    try:
        runConfig = copy.deepcopy(project.config)

        def validateRunConfig():
            if project.loadConfig() != runConfig:
                raise ValueError("This project changed in another session. Reload it before running.")

        state.getJobStore().submit(project.projectName, {"runConfig": runConfig}, validate=validateRunConfig)
    except (ActiveJobExistsError, OSError, ValueError) as error:
        st.toast(f":red[{error}]", icon="⚠️")
    else:
        st.rerun()


@st.fragment(run_every=1)
def displayJobStatus():
    # The latest run's status as a small badge. Refreshes every second; a change in the job's state reruns the
    # whole app so the buttons update.
    project = state.getProject()
    job = state.getJobStore().latest(project.projectName) if project.projectName else None
    if state.jobSignature(job) != st.session_state.get("observedJob"):
        st.rerun()
    if not job or state.isReadOnly():
        return
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        _showStatus(project, job)


def _showStatus(project, job):
    status = job["status"]
    if status in ("queued", "running"):
        if job["cancelRequested"]:
            st.badge(
                "Stopping attacks…", color="orange", icon=":material/hourglass_top:",
                help="Model and dataset preparation may need to finish first.",
            )
        else:
            progressText = describeProgress(job)
            if job["fraction"] is not None:
                progressText += f" · {job['fraction']:.0%}"
            st.badge(progressText, color="blue", icon=":material/progress_activity:")
        if not workerLock.isWorkerRunning(project.workspacePath):
            st.badge(
                "Worker not running", color="orange", icon=":material/warning:",
                help="Start the app with `python -m src.main` to resume queued jobs.",
            )
    elif status == "cancelled":
        st.badge("Run cancelled", color="gray", icon=":material/block:", help="Previous results were preserved.")
    elif status == "failed":
        # One badge with the start of the error; the whole error is in its tooltip.
        st.badge(f"Run failed: {_shorten(job['error'], 50)}", color="red", icon=":material/error:", help=job["error"])
    elif status == "completed":
        st.badge("Run completed", color="green", icon=":material/check_circle:")
        common.pageLink("Results", label="See results", icon=":material/bar_chart:")


def describeProgress(job):
    # e.g. "Running Foolbox FGSM (3 of 3)…" rather than "Running: Running Foolbox FGSM (3 of 3)…".
    message = (job["message"] or "").strip()
    if not message or message.lower() == job["status"]:
        return job["status"].capitalize()
    if message.lower().startswith(job["status"]):
        return message
    return f"{job['status'].capitalize()}: {message}"


def _shorten(text, limit=80):
    text = str(text or "")
    return text if len(text) <= limit else text[: limit - 1] + "…"


@st.dialog("Cancel attacks?")
def cancelAttacksDialog(jobId):
    st.warning("Cancel this run? Previous results will be preserved. Model and dataset preparation may need to finish first.")
    confirm, keep = st.columns(2)
    if confirm.button(":red[Cancel Attacks]", key="confirm_cancel_attacks"):
        try:
            state.getJobStore().requestCancel(jobId)
        except (InvalidJobStateError, JobNotFoundError, OSError, sqlite3.Error) as error:
            st.error(str(error))
        else:
            st.rerun()
    if keep.button("Keep Running", key="keep_attacks_running"):
        st.rerun()
