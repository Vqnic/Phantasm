# Exports of all of an attack's images run in background threads, so they keep going while the user does other
# things in the app, and any page view can show how far along they are. Lives for as long as the app is running.
import threading

_lock = threading.Lock()
_exports = {}  # export key -> {"label", "running", "done", "total", "error"}


def exportKey(runId, attackID):
    return f"{runId}:{attackID}"


def start(key, export, label="images"):
    # Run export(progress) in the background; progress(done, total) reports pairs written. Ignored if already running.
    # label names the export in the bottom bar, e.g. "Foolbox FGSM".
    with _lock:
        if key in _exports and _exports[key]["running"]:
            return
        status = {"label": label, "running": True, "done": 0, "total": 0, "error": None}
        _exports[key] = status

    def progress(done, total):
        status["done"], status["total"] = done, total

    def work():
        try:
            if export(progress) is None:
                status["error"] = "There were no images to export."
        except Exception as error:
            status["error"] = str(error)
        finally:
            status["running"] = False

    threading.Thread(target=work, name=f"export-{key}", daemon=True).start()


def runningExports():
    # [(key, status copy)] for every export still in progress, oldest first.
    with _lock:
        return [(key, dict(status)) for key, status in _exports.items() if status["running"]]


def getStatus(key):
    # A copy of the export's status, or None if it was never started while the app has been running.
    with _lock:
        status = _exports.get(key)
        return dict(status) if status else None
