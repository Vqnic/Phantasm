import threading
import traceback


class BackgroundTask:
    # Runs target(progressCallback) in a thread so Streamlit reruns can't interrupt it.
    # The thread only touches this object; the script reads it and applies the result.

    def __init__(self, target, context=None):
        self.context = context or {}
        self.fraction = 0.0
        self.text = ""
        self.result = None
        self.error = None
        self.done = False
        threading.Thread(target=self._run, args=(target,), daemon=True).start()

    def _updateProgress(self, fraction, text):
        self.fraction = min(max(float(fraction), 0.0), 1.0)
        self.text = text

    def _run(self, target):
        try:
            self.result = target(self._updateProgress)
        except Exception as error:
            traceback.print_exc()
            self.error = error
        finally:
            self.done = True
