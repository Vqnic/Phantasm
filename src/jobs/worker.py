import multiprocessing
import os
import threading
import time
import traceback

from torch.utils.data import DataLoader, Subset

import src.storageManager as storageManager
from src.evaluation import evaluationRunner, provenance
from src.jobs.jobStore import JobCancelled
from src.jobs.workerLock import WorkerLock
from src.resources import catalog, datasets, models


def executeJob(store, job, evaluationStarted=None):
    project = storageManager.StorageManager(job["projectName"], persistSelection=False)
    request = job["config"]
    config = request["runConfig"]
    modelName = config["model"]
    datasetName = config["dataset"]
    testSize = config["testSize"]

    lastCheck = 0.0

    def cancellationCheck():
        nonlocal lastCheck
        now = time.monotonic()
        if now - lastCheck >= 0.25:
            store.checkCancellation(job["id"])
            lastCheck = now

    def progress(message):
        store.checkCancellation(job["id"])
        store.updateProgress(job["id"], message)

    def publishRun(runId, results, retainedImages, runConfig):
        store.publishRun(
            job["id"], runId,
            lambda: project.commitRun(runId, results, retainedImages, runConfig, saveAsSnapshot=True),
        )

    def runStarted(runId):
        store.setRunId(job["id"], runId)
        if evaluationStarted is not None:
            evaluationStarted()

    progress(f"Loading {modelName}...")
    modelInfo = models.loadModel(modelName, datasetName)
    modelSpec = catalog.getModelSpec(modelName, datasetName)
    datasetsRoot = os.path.join(catalog.DATA_PATH, "datasets")
    progress(f"Preparing {datasetName}...")
    datasets.ensureDatasetDownloaded(datasetName, datasetsRoot)
    dataset, loader, classNames = datasets.loadTestLoader(
        datasetName,
        datasetsRoot,
        imageShape=tuple(modelSpec["input_shape"]),
        numWorkers=0,
        resizeSize=modelSpec.get("resize_size"),
    )
    if testSize == "Quick Test - 100 images":
        indices = list(range(min(100, len(dataset))))
        loader = DataLoader(Subset(dataset, indices), batch_size=loader.batch_size, num_workers=loader.num_workers)
    elif testSize == "Full Test - All images":
        indices = list(range(len(dataset)))
    else:
        raise ValueError(f"Unknown test size: {testSize}")

    context = {
        "projectName": project.projectName,
        "model": modelName,
        "datasetName": datasetName,
        "testSizeOption": testSize,
        "datasetCount": len(indices),
        "datasetIndicesSignature": project.createDatasetIndicesSignature(indices),
        "provenance": provenance.buildRunProvenance(modelName, datasetName, modelInfo, dataset),
    }
    return evaluationRunner.runEvaluation(
        project, config, loader, modelInfo["model"], modelInfo["normalization"], context,
        classNames, indices, progress, runStarted,
        cancellationCheck=cancellationCheck, publishRun=publishRun,
    )


def recoverInterruptedJobs(store):
    for job in store.running():
        project = storageManager.StorageManager(job["projectName"], persistSelection=False)
        if job["runId"] and project.getLatestRunId() == job["runId"]:
            store.recoverCompleted(job["id"], job["runId"])
        else:
            if job["runId"]:
                project.abortRun(job["runId"])
            if job["cancelRequested"]:
                store.finishCancelled(job["id"])
            else:
                store.fail(job["id"], "Worker stopped while the run was in progress.")


def processJob(store, job, evaluationStarted=None):
    try:
        executeJob(store, job, evaluationStarted)
    except JobCancelled:
        store.finishCancelled(job["id"])
    except Exception as error:
        traceback.print_exc()
        store.fail(job["id"], f"{type(error).__name__}: {error}")


def _runJobInChild(workspacePath, job, evaluationStarted):
    from src.jobs.jobStore import JobStore

    parent = multiprocessing.parent_process()
    if parent is not None:
        def watchParent():
            parent.join()
            os._exit(1)

        threading.Thread(target=watchParent, daemon=True).start()
    lock = WorkerLock(os.path.join(workspacePath, ".job-process"))
    if not lock.acquire():
        raise RuntimeError("Another job process is still running.")
    try:
        store = JobStore(workspacePath)
        current = store.get(job["id"])
        if current is not None and current["status"] == "running":
            processJob(store, current, evaluationStarted.set)
    finally:
        lock.release()


def runJobProcess(store, job):
    context = multiprocessing.get_context("spawn")
    evaluationStarted = context.Event()
    process = context.Process(
        target=_runJobInChild,
        args=(store.workspacePath, job, evaluationStarted),
    )
    process.start()
    try:
        while process.is_alive():
            current = store.get(job["id"])
            if current["status"] == "running" and current["cancelRequested"] and evaluationStarted.is_set():
                process.terminate()
                break
            process.join(timeout=0.25)
        process.join()
    finally:
        if process.is_alive():
            while process.is_alive() and not evaluationStarted.is_set():
                process.join(timeout=0.25)
            if process.is_alive():
                process.terminate()
            process.join()

    current = store.get(job["id"])
    if current["status"] == "running":
        project = storageManager.StorageManager(job["projectName"], persistSelection=False)
        if current["runId"] and project.getLatestRunId() == current["runId"]:
            store.recoverCompleted(job["id"], current["runId"])
        else:
            if current["runId"]:
                project.abortRun(current["runId"])
            if current["cancelRequested"]:
                store.finishCancelled(job["id"])
            else:
                store.fail(job["id"], f"Worker process stopped unexpectedly (exit code {process.exitcode}).")


def runWorker(store, uiProcess):
    lock = WorkerLock(os.path.join(store.workspacePath, ".job-process"))
    while not lock.acquire():
        time.sleep(0.25)
    try:
        recoverInterruptedJobs(store)
    finally:
        lock.release()
    while True:
        if uiProcess.poll() is not None:
            raise RuntimeError(f"Streamlit stopped unexpectedly (exit code {uiProcess.returncode}).")
        job = store.claim()
        if job is None:
            time.sleep(0.5)
            continue
        runJobProcess(store, job)
