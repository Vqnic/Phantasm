import errno
import os

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class WorkerLock:
    def __init__(self, workspacePath):
        os.makedirs(workspacePath, exist_ok=True)
        self.path = os.path.join(workspacePath, "worker.lock")
        self.file = None

    def acquire(self):
        if self.file is not None:
            raise RuntimeError("Worker lock is already held")
        file = open(self.path, "a+b")
        try:
            file.seek(0)
            if os.name == "nt":
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            file.close()
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise
        self.file = file
        return True

    def release(self):
        if self.file is None:
            return
        try:
            self.file.seek(0)
            if os.name == "nt":
                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        finally:
            self.file.close()
            self.file = None


def isWorkerRunning(workspacePath):
    lock = WorkerLock(workspacePath)
    if not lock.acquire():
        return True
    lock.release()
    return False
