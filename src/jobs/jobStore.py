"""SQLite-backed job queue for background work.

``JobStore(workspacePath)`` treats ``workspacePath`` as a directory and stores
jobs in ``jobs.sqlite3`` inside it. Each operation opens its own SQLite
connection, so instances can safely be used by separate threads or processes.

The public methods return job dictionaries with the keys ``id``,
``projectName``, ``config``, ``status``, ``message``, ``fraction``, ``runId``,
``error``, and ``cancelRequested``. Statuses are ``queued``, ``running``,
``completed``, ``failed``, and ``cancelled``. A project's queued and running
jobs are protected by a SQLite partial unique index. Duplicate active submissions raise
``ActiveJobExistsError``.

``failInterrupted()`` marks interrupted running jobs failed or cancelled if
cancellation was requested. Call it only after a launcher singleton has
established exclusive worker ownership; this class does not establish that
ownership itself.
"""

import json
import math
import os
import sqlite3
import uuid
from contextlib import contextmanager


class ActiveJobExistsError(RuntimeError):
    """Raised when a project already has a queued or running job."""


class JobNotFoundError(KeyError):
    """Raised when a requested job does not exist."""


class InvalidJobStateError(RuntimeError):
    """Raised when an operation is not valid for the job's current state."""


class JobCancelled(Exception):
    """Raised when a running job has a durable cancellation request."""


class JobStore:
    """Persist and coordinate background jobs in a workspace directory."""

    def __init__(self, workspacePath):
        self.workspacePath = os.fspath(workspacePath)
        os.makedirs(self.workspacePath, exist_ok=True)
        self.databasePath = os.path.join(self.workspacePath, "jobs.sqlite3")
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.databasePath, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _transaction(self):
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._transaction() as connection:
            table = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'jobs'"
            ).fetchone()
            if table is None:
                self._create_jobs_table(connection)
            else:
                columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(jobs)")
                }
                schema = table["sql"] or ""
                if "cancel_requested" not in columns or "'cancelled'" not in schema.lower():
                    self._migrate_jobs_table(connection, columns)
            self._create_active_index(connection)

    @staticmethod
    def _create_jobs_table(connection, table_name="jobs"):
        connection.execute(
            """
            CREATE TABLE {} (
                id TEXT PRIMARY KEY,
                project_name TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('queued', 'running', 'completed', 'failed', 'cancelled')
                ),
                message TEXT NOT NULL,
                fraction REAL,
                run_id TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                cancel_requested INTEGER NOT NULL DEFAULT 0
            )
            """.format(table_name)
        )

    @staticmethod
    def _create_active_index(connection):
        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_job_per_project
            ON jobs(project_name)
            WHERE status IN ('queued', 'running')
            """
        )

    def _migrate_jobs_table(self, connection, columns):
        legacy_name = "jobs__migration"
        connection.execute("DROP INDEX IF EXISTS one_active_job_per_project")
        connection.execute("ALTER TABLE jobs RENAME TO {}".format(legacy_name))
        self._create_jobs_table(connection)
        cancel_expression = (
            "COALESCE(cancel_requested, 0)"
            if "cancel_requested" in columns
            else "0"
        )
        connection.execute(
            """
            INSERT INTO jobs (
                rowid, id, project_name, config_json, status, message, fraction,
                run_id, error, created_at, cancel_requested
            )
            SELECT rowid, id, project_name, config_json, status, message, fraction,
                   run_id, error, created_at, {}
            FROM {}
            """.format(cancel_expression, legacy_name)
        )
        connection.execute("DROP TABLE {}".format(legacy_name))

    @staticmethod
    def _job(row):
        if row is None:
            return None
        return {
            "id": row["id"],
            "projectName": row["project_name"],
            "config": json.loads(row["config_json"]),
            "status": row["status"],
            "message": row["message"],
            "fraction": row["fraction"],
            "runId": row["run_id"],
            "error": row["error"],
            "cancelRequested": bool(row["cancel_requested"]),
        }

    @staticmethod
    def _validate_project(projectName):
        if not isinstance(projectName, str) or not projectName.strip():
            raise ValueError("projectName must be a non-empty string")

    def submit(self, projectName, config, validate=None):
        """Queue a frozen JSON snapshot of config for projectName.

        Raises ``ActiveJobExistsError`` if that project already has an active
        job. JSON encoding errors are propagated to the caller.
        """
        self._validate_project(projectName)
        config_json = json.dumps(
            config, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        job_id = str(uuid.uuid4())
        with self._transaction() as connection:
            existing = connection.execute(
                """
                SELECT id FROM jobs
                WHERE project_name = ? AND status IN ('queued', 'running')
                LIMIT 1
                """,
                (projectName,),
            ).fetchone()
            if existing is not None:
                raise ActiveJobExistsError(
                    "project {!r} already has an active job".format(projectName)
                )
            if validate is not None:
                validate()
            try:
                connection.execute(
                    """
                    INSERT INTO jobs
                        (id, project_name, config_json, status, message, fraction,
                         run_id, error, created_at)
                    VALUES (?, ?, ?, 'queued', 'Queued', NULL, NULL, NULL,
                            strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                    """,
                    (job_id, projectName, config_json),
                )
            except sqlite3.IntegrityError as exc:
                existing = connection.execute(
                    """
                    SELECT id FROM jobs
                    WHERE project_name = ? AND status IN ('queued', 'running')
                    LIMIT 1
                    """,
                    (projectName,),
                ).fetchone()
                if existing is not None:
                    raise ActiveJobExistsError(
                        "project {!r} already has an active job".format(projectName)
                    ) from exc
                raise
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return self._job(row)

    @contextmanager
    def projectMutation(self, projectName):
        """Serialize project changes with submissions and reject changes during an active job."""
        self._validate_project(projectName)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT id FROM jobs WHERE project_name = ? AND status IN ('queued', 'running')",
                (projectName,),
            ).fetchone()
            if row is not None:
                raise ActiveJobExistsError(f"Project '{projectName}' has an active job")
            yield

    def claim(self):
        """Atomically claim and return the oldest queued job, or ``None``."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                """
                UPDATE jobs SET status = 'running', message = 'Running'
                WHERE id = ? AND status = 'queued'
                """,
                (row["id"],),
            )
            claimed = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (row["id"],)
            ).fetchone()
            return self._job(claimed)

    def updateProgress(self, jobId, message, fraction=None):
        """Set a running job's progress message and optional 0-to-1 fraction."""
        if not isinstance(message, str):
            raise TypeError("message must be a string")
        if fraction is not None:
            if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
                raise TypeError("fraction must be a number or None")
            if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("fraction must be between 0 and 1")
            fraction = float(fraction)
        with self._transaction() as connection:
            self._require_status(connection, jobId, ("running",))
            connection.execute(
                "UPDATE jobs SET message = ?, fraction = ? WHERE id = ?",
                (message, fraction, jobId),
            )
            return self._job(
                connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (jobId,)
                ).fetchone()
            )

    def complete(self, jobId, runId):
        """Mark a running job completed and associate its result runId."""
        if not isinstance(runId, str) or not runId:
            raise ValueError("runId must be a non-empty string")
        with self._transaction() as connection:
            row = self._require_status(connection, jobId, ("running",))
            if row["cancel_requested"]:
                raise InvalidJobStateError(
                    "job {!r} has a cancellation request".format(jobId)
                )
            connection.execute(
                """
                UPDATE jobs
                SET status = 'completed', message = 'Completed', fraction = 1.0,
                    run_id = ?, error = NULL
                WHERE id = ?
                """,
                (runId, jobId),
            )
            return self._job(
                connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (jobId,)
                ).fetchone()
            )

    def requestCancel(self, jobId):
        """Cancel a queued job or durably request cancellation of a running job."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (jobId,)
            ).fetchone()
            if row is None:
                raise JobNotFoundError(jobId)
            if row["status"] == "queued":
                connection.execute(
                    """
                    UPDATE jobs
                    SET status = 'cancelled', message = 'Cancelled',
                        cancel_requested = 1
                    WHERE id = ?
                    """,
                    (jobId,),
                )
            elif row["status"] == "running":
                connection.execute(
                    "UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (jobId,)
                )
            else:
                raise InvalidJobStateError(
                    "job {!r} is {!r}; expected queued or running".format(
                        jobId, row["status"]
                    )
                )
            return self._job(
                connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (jobId,)
                ).fetchone()
            )

    def checkCancellation(self, jobId):
        """Raise ``JobCancelled`` when a running job has been cancelled."""
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT status, cancel_requested FROM jobs WHERE id = ?", (jobId,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise JobNotFoundError(jobId)
        if row["status"] != "running":
            raise InvalidJobStateError(
                "job {!r} is {!r}; expected running".format(jobId, row["status"])
            )
        if row["cancel_requested"]:
            raise JobCancelled(jobId)
        return False

    def finishCancelled(self, jobId):
        """Finish a running job after its cancellation request has been observed."""
        with self._transaction() as connection:
            row = self._require_status(connection, jobId, ("running",))
            if not row["cancel_requested"]:
                raise InvalidJobStateError(
                    "job {!r} has no cancellation request".format(jobId)
                )
            connection.execute(
                "UPDATE jobs SET status = 'cancelled', message = 'Cancelled' WHERE id = ?",
                (jobId,),
            )
            return self._job(
                connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (jobId,)
                ).fetchone()
            )

    def publishRun(self, jobId, runId, publish):
        """Publish and complete a running job while excluding cancellation races.

        ``publish`` must perform the publication operation and accept no
        arguments. The callback runs while this store holds its write
        transaction; keep it limited to the publication step.
        """
        if not isinstance(runId, str) or not runId:
            raise ValueError("runId must be a non-empty string")
        if not callable(publish):
            raise TypeError("publish must be callable")
        with self._transaction() as connection:
            row = self._require_status(connection, jobId, ("running",))
            if row["cancel_requested"]:
                raise JobCancelled(jobId)
            publish()
            connection.execute(
                """
                UPDATE jobs
                SET status = 'completed', message = 'Completed', fraction = 1.0,
                    run_id = ?, error = NULL
                WHERE id = ?
                """,
                (runId, jobId),
            )
            return self._job(
                connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (jobId,)
                ).fetchone()
            )

    def recoverCompleted(self, jobId, runId):
        """Record completion after verifying publication during exclusive recovery.

        The caller must establish exclusive worker ownership and verify that
        the run is already published before calling this method.
        """
        if not isinstance(runId, str) or not runId:
            raise ValueError("runId must be a non-empty string")
        with self._transaction() as connection:
            self._require_status(connection, jobId, ("running",))
            connection.execute(
                """
                UPDATE jobs
                SET status = 'completed', message = 'Completed', fraction = 1.0,
                    run_id = ?, error = NULL
                WHERE id = ?
                """,
                (runId, jobId),
            )
            return self._job(
                connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (jobId,)
                ).fetchone()
            )

    def setRunId(self, jobId, runId):
        if not isinstance(runId, str) or not runId:
            raise ValueError("runId must be a non-empty string")
        with self._transaction() as connection:
            self._require_status(connection, jobId, ("running",))
            connection.execute("UPDATE jobs SET run_id = ? WHERE id = ?", (runId, jobId))

    def running(self):
        connection = self._connect()
        try:
            return [self._job(row) for row in connection.execute(
                "SELECT * FROM jobs WHERE status = 'running' ORDER BY rowid"
            ).fetchall()]
        finally:
            connection.close()

    def fail(self, jobId, error):
        """Mark a queued or running job failed, preserving its error text."""
        if not isinstance(error, str):
            raise TypeError("error must be a string")
        with self._transaction() as connection:
            self._require_status(connection, jobId, ("queued", "running"))
            connection.execute(
                """
                UPDATE jobs
                SET status = 'failed', message = 'Failed', error = ?
                WHERE id = ?
                """,
                (error, jobId),
            )
            return self._job(
                connection.execute(
                    "SELECT * FROM jobs WHERE id = ?", (jobId,)
                ).fetchone()
            )

    def latest(self, projectName):
        """Return the most recently submitted job for a project, or ``None``."""
        self._validate_project(projectName)
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT * FROM jobs WHERE project_name = ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (projectName,),
            ).fetchone()
            return self._job(row)
        finally:
            connection.close()

    def get(self, jobId):
        """Return a job by ID, or ``None`` if it does not exist."""
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (jobId,)
            ).fetchone()
            return self._job(row)
        finally:
            connection.close()

    def failInterrupted(self):
        """Fail all running jobs after exclusive launcher ownership is secured.

        The caller is responsible for ensuring no other worker owns these
        jobs. Returns the number of jobs changed.
        """
        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = CASE
                        WHEN cancel_requested = 1 THEN 'cancelled'
                        ELSE 'failed'
                    END,
                    message = CASE
                        WHEN cancel_requested = 1 THEN 'Cancelled'
                        ELSE 'Worker interrupted'
                    END,
                    error = CASE
                        WHEN cancel_requested = 1 THEN NULL
                        ELSE 'Worker stopped while job was running.'
                    END
                WHERE status = 'running'
                """
            )
            return cursor.rowcount

    @staticmethod
    def _require_status(connection, jobId, allowed):
        row = connection.execute(
            "SELECT status, cancel_requested FROM jobs WHERE id = ?", (jobId,)
        ).fetchone()
        if row is None:
            raise JobNotFoundError(jobId)
        if row["status"] not in allowed:
            raise InvalidJobStateError(
                "job {!r} is {!r}; expected {}".format(
                    jobId, row["status"], " or ".join(allowed)
                )
            )
        return row
