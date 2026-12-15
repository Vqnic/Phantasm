"""Session state shared by every page.

Holds the open project, the job store, the run whose results are shown, and whether the UI is read-only
because a saved snapshot is being viewed. Pages read from here instead of from each other.
"""
import os

import streamlit as st

import src.storageManager as storageManager
from src.jobs.jobStore import JobStore
from src.resources import catalog, datasets


def initialise():
    # Runs at the start of every rerun, before any page is drawn.
    if "configManager" not in st.session_state:
        st.session_state.configManager = storageManager.StorageManager()
    project = getProject()
    if st.session_state.get("jobStoreWorkspace") != project.workspacePath:
        st.session_state.jobStore = JobStore(project.workspacePath)
        st.session_state.jobStoreWorkspace = project.workspacePath

    # Restore the current project's last run whenever this session sees a different project
    # (covers app start, project creation, deletion, and switching).
    if st.session_state.get("resultsProjectName") != project.projectName:
        loadRunSnapshotIntoSession()
        st.session_state.resultsProjectName = project.projectName

    currentJob = getJobStore().latest(project.projectName) if project.projectName else None
    st.session_state.currentJob = currentJob
    signature = jobSignature(currentJob)
    if st.session_state.get("observedJob") != signature:
        if currentJob and currentJob["status"] == "completed" and not getViewingSnapshot():
            loadRunSnapshotIntoSession()
        st.session_state.observedJob = signature
    st.session_state.attacks_running = bool(currentJob and currentJob["status"] in ("queued", "running"))


def getProject():
    return st.session_state.configManager


def getJobStore():
    return st.session_state.jobStore


def getCurrentJob():
    # The project's latest job as of this rerun (None if it has never run).
    return st.session_state.get("currentJob")


def isRunning():
    return bool(st.session_state.get("attacks_running", False))


def jobSignature(job):
    return (getProject().projectName, job["id"], job["status"], job["runId"], job["cancelRequested"]) if job else (getProject().projectName,)


def loadRunSnapshotIntoSession(snapshot=None):
    # Sync session results with a run snapshot; defaults to the project's latest committed run.
    if snapshot is None:
        snapshot = getProject().loadLatestRun() if getProject().projectName else None
        st.session_state.pop("viewingSnapshot", None)
    if isinstance(snapshot, dict):
        st.session_state.attackResults = snapshot.get("results")
        st.session_state.retainedAttackImages = snapshot.get("retainedImages")
        st.session_state.runCreatedAt = snapshot.get("createdAt")
        st.session_state.runId = snapshot.get("runId")
    else:
        st.session_state.pop("attackResults", None)
        st.session_state.pop("retainedAttackImages", None)
        st.session_state.pop("runCreatedAt", None)
        st.session_state.pop("runId", None)


def getViewingSnapshot():
    # {"runId", "name", "config"} while a previous run is being viewed, otherwise None.
    return st.session_state.get("viewingSnapshot")


def isReadOnly():
    return getViewingSnapshot() is not None


def stopViewingSnapshot():
    # Back to the current project: its latest run, and "Current project" in the Previous Runs chooser.
    loadRunSnapshotIntoSession()
    st.session_state.reset_snapshot_selection = True


def getDisplayedConfig():
    # The settings the pages show: the snapshot's saved settings while viewing one, else the live project's.
    viewing = getViewingSnapshot()
    return viewing["config"] if viewing else getProject().config


def getDisplayedAttacks():
    viewing = getViewingSnapshot()
    return viewing["config"].get("attacks", []) if viewing else getProject().getAttacks()


def getDatasetProblem(datasetName):
    # Why a local dataset can't be used yet (its files are missing), or None.
    if datasetName not in datasets.getDatasetNames():
        return None
    return datasets.getLocalDatasetProblem(datasetName, os.path.join(catalog.DATA_PATH, "datasets"))
