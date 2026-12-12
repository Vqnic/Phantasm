import os
import subprocess
import sys

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def main():
    import src.storageManager as storageManager
    from src.jobs.jobStore import JobStore
    from src.jobs.workerLock import WorkerLock
    from src.jobs.worker import runWorker

    project = storageManager.StorageManager(persistSelection=False)
    lock = WorkerLock(project.workspacePath)
    if not lock.acquire():
        raise RuntimeError("A Phantasm worker is already running for this workspace.")
    uiProcess = None
    try:
        store = JobStore(project.workspacePath)
        gui = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "gui.py")
        uiProcess = subprocess.Popen([sys.executable, "-m", "streamlit", "run", gui, *sys.argv[1:]])
        runWorker(store, uiProcess)
    except KeyboardInterrupt:
        print("\nStopping Phantasm.")
    finally:
        if uiProcess is not None and uiProcess.poll() is None:
            uiProcess.terminate()
            try:
                uiProcess.wait(timeout=10)
            except subprocess.TimeoutExpired:
                uiProcess.kill()
                uiProcess.wait()
        lock.release()


if __name__ == "__main__":
    main()
