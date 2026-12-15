import io
import json
import logging
import os
import re
import shutil
import time
import uuid
import zipfile
import hashlib
import copy
import tempfile

import torch
from PIL import Image

from src.jobs.jobStore import JobStore
from src.main import DATA_PATH


def sanitizeFileComponent(value):
    allowed = []
    for char in str(value):
        if char.isalnum() or char in ("-", "_"):
            allowed.append(char)
        elif char in (" ", "."):
            allowed.append("_")
    return "".join(allowed).strip("_") or "attack"


def loadPngAsBytes(filePath):
    try:
        with open(filePath, "rb") as file:
            return file.read()
    except OSError as error:
        logging.getLogger(__name__).warning("Could not read image %s: %s", filePath, error)
        return None


def _className(classIndex, datasetClassNames):
    if 0 <= classIndex < len(datasetClassNames):
        return datasetClassNames[classIndex]
    return f"Unknown ({classIndex})"


class StorageManager:
    PROJECT_NAME_PATTERN = re.compile(r"[A-Za-z0-9]+\Z")
    SNAPSHOT_SCHEMA_VERSION = 1

    def __init__(self, projectName=None, persistSelection=True):
        legacyDataPath = DATA_PATH
        self.workspacePath = os.path.join(legacyDataPath, "workspace")
        self.dataPath = os.path.join(self.workspacePath, "drafts")
        os.makedirs(self.dataPath, exist_ok=True)
        self.projectName = None
        self.config = self._emptyConfig()

        self._migrateLegacyProjects(legacyDataPath)
        projects = self.getProjects()
        if not projects:
            self.addProject("Default")
            projects = self.getProjects()
        if projectName is not None:
            self.selectProject(projectName, persistSelection=persistSelection)
        elif projects:
            selectionPath = os.path.join(self.workspacePath, "selectedDraft.json")
            try:
                with open(selectionPath, "r", encoding="utf-8") as file:
                    selected = json.load(file).get("draft")
            except FileNotFoundError:
                selected = None
            self.selectProject(selected if selected in projects else projects[0], persistSelection=persistSelection)

    @staticmethod
    def _emptyConfig():
        return {"model": "", "dataset": None, "testSize": "Quick Test - 100 images", "attacks": [], "seed": None}

    def _migrateLegacyProjects(self, legacyDataPath):
        marker = os.path.join(self.workspacePath, "migration-v1.json")
        if os.path.exists(marker):
            return
        for name in os.listdir(legacyDataPath):
            source = os.path.join(legacyDataPath, name)
            sourceConfig = os.path.join(source, "attackConfig.json")
            if not self.PROJECT_NAME_PATTERN.fullmatch(name) or not os.path.isfile(sourceConfig):
                continue
            with open(sourceConfig, "r", encoding="utf-8") as file:
                config = json.load(file)
            if not isinstance(config, dict) or not isinstance(config.get("attacks"), list):
                raise ValueError(f"Cannot migrate invalid configuration for {name}")
            pointerPath = os.path.join(source, "runs", "latest.json")
            if os.path.isfile(pointerPath):
                with open(pointerPath, "r", encoding="utf-8") as file:
                    pointer = json.load(file)
                runId = pointer.get("runId")
                if not isinstance(runId, str) or os.path.basename(runId) != runId:
                    raise ValueError(f"Invalid latest run for {name}")
                with open(os.path.join(source, "runs", runId, "snapshot.json"), "r", encoding="utf-8") as file:
                    snapshot = json.load(file)
                context = snapshot.get("results", {}).get("evaluationContext", {})
                config["dataset"] = context.get("datasetName")
                config["testSize"] = context.get("testSizeOption") or "Quick Test - 100 images"
            else:
                config.setdefault("dataset", None)
                config.setdefault("testSize", "Quick Test - 100 images")
            target = os.path.join(self.dataPath, name)
            os.makedirs(target, exist_ok=True)
            targetConfig = os.path.join(target, "attackConfig.json")
            if not os.path.exists(targetConfig):
                self._writeJsonAtomic(targetConfig, config)
        self._writeJsonAtomic(marker, {"version": 1})

    @classmethod
    def _validateProjectName(cls, projectName):
        if not isinstance(projectName, str) or not cls.PROJECT_NAME_PATTERN.fullmatch(projectName):
            raise ValueError("Project names must contain only ASCII letters and numbers")

    def getProjects(self):
        if not os.path.isdir(self.dataPath):
            return []

        projects = []
        for name in os.listdir(self.dataPath):
            projectPath = os.path.join(self.dataPath, name)
            if (
                self.PROJECT_NAME_PATTERN.fullmatch(name)
                and os.path.isdir(projectPath)
                and os.path.isfile(os.path.join(projectPath, "attackConfig.json"))
            ):
                projects.append(name)
        return sorted(projects, key=str.casefold)

    def loadConfig(self, projectName=None):
        projectName = self.projectName if projectName is None else projectName
        if projectName is None:
            return self._emptyConfig()
        self._validateProjectName(projectName)

        attacksPath = os.path.join(self.dataPath, projectName, "attackConfig.json")
        with open(attacksPath, "r", encoding="utf-8") as file:
            config = json.load(file)
        if not isinstance(config, dict) or not isinstance(config.get("attacks"), list):
            raise ValueError("Project attacks must contain an attacks list")
        return config

    def selectProject(self, projectName, persistSelection=True):
        self._validateProjectName(projectName)
        if projectName not in self.getProjects():
            raise ValueError(f"Project '{projectName}' does not exist")

        config = self.loadConfig(projectName)
        if persistSelection:
            self._writeJsonAtomic(os.path.join(self.workspacePath, "selectedDraft.json"), {"draft": projectName})
        self.projectName = projectName
        self.config = config

    def addProject(self, projectName):
        self._validateProjectName(projectName)
        if any(name.casefold() == projectName.casefold() for name in self.getProjects()):
            raise ValueError(f"Project '{projectName}' already exists")

        projectPath = os.path.join(self.dataPath, projectName)
        if os.path.exists(projectPath):
            raise ValueError(f"A folder named '{projectName}' already exists")

        config = self._emptyConfig()
        os.mkdir(projectPath)
        try:
            os.mkdir(os.path.join(projectPath, "input_images"))
            os.mkdir(os.path.join(projectPath, "output_images"))
            with open(os.path.join(projectPath, "attackConfig.json"), "w", encoding="utf-8") as file:
                json.dump(config, file, indent=4)
        except OSError:
            shutil.rmtree(projectPath)
            raise
        return projectName

    def deleteProject(self, projectName):
        self._validateProjectName(projectName)
        if projectName not in self.getProjects():
            raise ValueError(f"Project '{projectName}' does not exist")
        if len(self.getProjects()) == 1:
            raise ValueError("At least one project must remain")

        with JobStore(self.workspacePath).projectMutation(projectName):
            shutil.rmtree(os.path.join(self.dataPath, projectName))
        if self.projectName == projectName:
            self.projectName = None
            self.config = self._emptyConfig()
            remainingProjects = self.getProjects()
            if remainingProjects:
                nextProject = "defaultProject" if "defaultProject" in remainingProjects else remainingProjects[0]
                self.selectProject(nextProject)

    @staticmethod
    def _writeJsonAtomic(path, payload):
        fd, tempPath = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=4)
                file.flush()
                os.fsync(file.fileno())
            os.replace(tempPath, path)
        finally:
            if os.path.exists(tempPath):
                os.remove(tempPath)

    def saveConfig(self):
        if self.projectName is None:
            raise ValueError("Select a project before saving settings")
        if not isinstance(self.config, dict) or not isinstance(self.config.get("attacks"), list):
            raise ValueError("Config must contain an attacks list")

        attacksPath = os.path.join(self.dataPath, self.projectName, "attackConfig.json")
        with JobStore(self.workspacePath).projectMutation(self.projectName):
            self._writeJsonAtomic(attacksPath, self.config)

    def getAttacks(self):
        return self.config["attacks"]

    def getSeed(self):
        """Get the project's random seed. Returns None if not set."""
        return self.config.get("seed")

    def setSeed(self, seed):
        """Set the project's random seed and persist it. Use None to clear it."""
        if seed is not None and not isinstance(seed, int):
            raise ValueError("Seed must be an integer or None")
        self._updateConfig(seed=seed)

    def _updateConfig(self, **changes):
        updated = copy.deepcopy(self.config)
        updated.update(changes)
        previous = self.config
        self.config = updated
        try:
            self.saveConfig()
        except (OSError, ValueError, TypeError, RuntimeError):
            self.config = previous
            raise

    def generateRandomSeed(self):
        """Generate a new random seed and set it."""
        import random
        newSeed = random.randint(0, 2**31 - 1)
        self.setSeed(newSeed)
        return newSeed

    def clearSeed(self):
        """Clear the project's seed."""
        self.setSeed(None)

    def setModel(self, modelName):
        """Set the project's model and persist it."""
        if not isinstance(modelName, str):
            raise ValueError("Model name must be a string")
        self._updateConfig(model=modelName)

    def setDataset(self, datasetName):
        self._updateConfig(dataset=datasetName)

    def setTestSize(self, testSize):
        self._updateConfig(testSize=testSize)

    def addAttack(self, attackLib, attackName, attackParams=None, displayName=None):
        if attackParams is None:
            attackParams = {}
        if not isinstance(attackParams, dict):
            raise ValueError("Attack parameters must be an object")

        attacks = copy.deepcopy(self.getAttacks())
        name = " ".join(str(displayName or f"{attackLib} {attackName}").split())
        # Attack names label every chart, so two attacks in a project can't share one (case and spacing ignored).
        if any(self._attackNameKey(item) == name.casefold() for item in attacks):
            raise ValueError(f"An attack named '{name}' already exists in this project. Choose a different display name.")
        attack = {
            "attackID": max((item.get("attackID", -1) for item in attacks), default=-1) + 1,
            "attackLib": attackLib,
            "attackName": attackName,
            "attackParams": attackParams,
            "displayName": name,
        }
        attacks.append(attack)
        self._updateConfig(attacks=attacks)
        return attack

    @staticmethod
    def _attackNameKey(attack):
        name = attack.get("displayName") or f"{attack.get('attackLib', '')} {attack.get('attackName', '')}"
        return " ".join(str(name).split()).casefold()

    def deleteAttack(self, attackID):
        attacks = [attack for attack in self.getAttacks() if attack.get("attackID") != attackID]
        self._updateConfig(attacks=attacks)

    def _runsDir(self):
        if self.projectName is None:
            raise ValueError("Select a project before working with run snapshots")
        return os.path.join(self.workspacePath, "runs")

    def _runDir(self, runId):
        if not isinstance(runId, str) or not re.fullmatch(r"run-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", runId):
            raise ValueError("Invalid run ID")
        return os.path.join(self._runsDir(), runId)

    def _latestPointerPath(self):
        return os.path.join(self.dataPath, self.projectName, "latest.json")

    def _readRunSnapshot(self, runId):
        snapshotPath = os.path.join(self._runDir(runId), "snapshot.json")
        try:
            with open(snapshotPath, "r", encoding="utf-8") as file:
                payload = json.load(file)
        except FileNotFoundError:
            return None
        if not isinstance(payload, dict) or payload.get("schemaVersion") != self.SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported or invalid snapshot: {runId}")
        return payload

    def beginRun(self):
        """Create a staging directory for a new run and return its runId."""
        runId = time.strftime("run-%Y%m%d-%H%M%S") + f"-{uuid.uuid4().hex[:8]}"
        os.makedirs(os.path.join(self._runDir(runId), "images"), exist_ok=True)
        return runId

    def getRunImageDir(self, runId, attackID):
        """Create and return the image directory for one attack within a staged run."""
        attackDir = os.path.join(self._runDir(runId), "images", str(attackID))
        os.makedirs(attackDir, exist_ok=True)
        return attackDir

    def commitRun(self, runId, results, retainedImages, runConfig, saveAsSnapshot=False):
        """Publish a staged run only after its data and images have been written.

        With saveAsSnapshot, the run is also saved as a snapshot (named after its model and dataset) in the
        same write, so it is never published unsaved.
        """
        snapshotPath = os.path.join(self._runDir(runId), "snapshot.json")
        if os.path.exists(snapshotPath):
            raise ValueError("This run has already been committed")
        createdAt = time.strftime("%Y-%m-%d %H:%M:%S")
        payload = {
            "schemaVersion": self.SNAPSHOT_SCHEMA_VERSION,
            "runId": runId,
            "createdAt": createdAt,
            "projectName": self.projectName,
            "archived": bool(saveAsSnapshot),
            "archiveName": self.defaultSnapshotName(runConfig) if saveAsSnapshot else None,
            "config": copy.deepcopy(runConfig),
            "results": results,
            "retainedImages": retainedImages,
        }
        if saveAsSnapshot:
            payload["archivedAt"] = createdAt
        self._writeJsonAtomic(snapshotPath, payload)
        self._writeJsonAtomic(self._latestPointerPath(), {"runId": runId})

    @staticmethod
    def defaultSnapshotName(runConfig):
        # e.g. "RESNET-18 on CIFAR-10"; the snapshot list adds the run's date and time.
        config = runConfig if isinstance(runConfig, dict) else {}
        return f"{config.get('model') or 'Unknown model'} on {config.get('dataset') or 'unknown dataset'}"

    def abortRun(self, runId):
        """Discard a staged run that was never committed."""
        runDir = self._runDir(runId)
        if os.path.isdir(runDir) and not os.path.isfile(os.path.join(runDir, "snapshot.json")):
            shutil.rmtree(runDir)

    def getLatestRunId(self):
        """Return the runId of the latest committed run, or None."""
        try:
            with open(self._latestPointerPath(), "r", encoding="utf-8") as file:
                pointer = json.load(file)
        except FileNotFoundError:
            return None
        runId = pointer.get("runId") if isinstance(pointer, dict) else None
        if not isinstance(runId, str) or self._readRunSnapshot(runId) is None:
            raise ValueError("The latest run pointer references a missing or invalid snapshot")
        return runId

    def loadRun(self, runId):
        """Load one run snapshot. Returns the snapshot payload dict, or None."""
        return self._readRunSnapshot(runId)

    def loadLatestRun(self):
        """Load the project's latest committed run snapshot, or None."""
        runId = self.getLatestRunId()
        if runId is None:
            return None
        return self._readRunSnapshot(runId)

    def archiveLatestRun(self, archiveName):
        """Pin the latest run so future runs do not sweep it away."""
        if not isinstance(archiveName, str) or not archiveName.strip():
            raise ValueError("Snapshot name must not be empty")
        runId = self.getLatestRunId()
        if runId is None:
            raise ValueError("There is no completed run to snapshot")

        payload = self._readRunSnapshot(runId)
        if payload.get("archived"):
            raise ValueError("The latest run is already saved as a snapshot")
        payload["archived"] = True
        payload["archiveName"] = archiveName.strip()
        payload["archivedAt"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._writeJsonAtomic(os.path.join(self._runDir(runId), "snapshot.json"), payload)
        return runId

    def listArchivedRuns(self):
        """Return metadata for all pinned snapshots, newest first."""
        runsDir = self._runsDir()
        if not os.path.isdir(runsDir):
            return []

        archived = []
        for name in sorted(os.listdir(runsDir)):
            if not os.path.isdir(os.path.join(runsDir, name)):
                continue
            if not re.fullmatch(r"run-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", name):
                continue
            snapshot = self._readRunSnapshot(name)
            if snapshot is None or not snapshot.get("archived"):
                continue
            archived.append(
                {
                    "runId": snapshot.get("runId", name),
                    "archiveName": snapshot.get("archiveName"),
                    "createdAt": snapshot.get("createdAt"),
                    "archivedAt": snapshot.get("archivedAt"),
                    "projectName": snapshot.get("projectName"),
                }
            )
        archived.sort(key=lambda item: str(item.get("archivedAt") or ""), reverse=True)
        return archived

    def cloneSnapshot(self, runId, draftName):
        snapshot = self.loadRun(runId)
        if not snapshot or not snapshot.get("archived") or not isinstance(snapshot.get("config"), dict):
            raise ValueError("Snapshot configuration is unavailable")
        self.addProject(draftName)
        target = os.path.join(self.dataPath, draftName, "attackConfig.json")
        try:
            self._writeJsonAtomic(target, copy.deepcopy(snapshot["config"]))
        except (OSError, ValueError, TypeError):
            shutil.rmtree(os.path.join(self.dataPath, draftName))
            raise
        self.selectProject(draftName)

    def deleteArchivedRun(self, runId):
        """Delete a saved snapshot without deleting any draft's latest run."""
        snapshot = self._readRunSnapshot(runId)
        if snapshot is None or not snapshot.get("archived"):
            raise ValueError("That snapshot no longer exists")

        referenced = False
        for draft in self.getProjects():
            path = os.path.join(self.dataPath, draft, "latest.json")
            try:
                with open(path, "r", encoding="utf-8") as file:
                    pointer = json.load(file)
            except FileNotFoundError:
                continue
            if not isinstance(pointer, dict) or not isinstance(pointer.get("runId"), str):
                raise ValueError(f"Invalid latest run pointer for project {draft}")
            if pointer["runId"] == runId:
                referenced = True
                break

        if referenced:
            snapshot["archived"] = False
            snapshot["archiveName"] = None
            snapshot.pop("archivedAt", None)
            self._writeJsonAtomic(os.path.join(self._runDir(runId), "snapshot.json"), snapshot)
        else:
            shutil.rmtree(self._runDir(runId))

    def generateSelectedPairZip(self, attackInfo, pair, datasetClassNames):
        originalPath = pair.get("originalImagePath")
        adversarialPath = pair.get("adversarialImagePath")
        originalBytes = loadPngAsBytes(originalPath) if originalPath else None
        adversarialBytes = loadPngAsBytes(adversarialPath) if adversarialPath else None
        if originalBytes is None or adversarialBytes is None:
            return None

        displayName = attackInfo.get(
            "displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}"
        )
        datasetIndex = pair.get("datasetIndex", "?")
        groundTruth = int(pair.get("label", -1))
        cleanPrediction = int(pair.get("cleanPrediction", -1))
        adversarialPrediction = int(pair.get("adversarialPrediction", -1))
        metadata = {
            "projectName": self.projectName,
            "attackID": attackInfo.get("attackID"),
            "displayName": displayName,
            "attackLibrary": attackInfo.get("attackLib"),
            "attackType": attackInfo.get("attackName"),
            "attackParams": attackInfo.get("attackParams", {}),
            "datasetIndex": datasetIndex,
            "groundTruthLabel": {
                "index": groundTruth,
                "name": _className(groundTruth, datasetClassNames),
            },
            "cleanPrediction": {
                "index": cleanPrediction,
                "name": _className(cleanPrediction, datasetClassNames),
            },
            "adversarialPrediction": {
                "index": adversarialPrediction,
                "name": _className(adversarialPrediction, datasetClassNames),
            },
            "attackSucceeded": bool(pair.get("attackSucceeded")),
        }
        fileStem = (
            f"{sanitizeFileComponent(displayName)}_"
            f"{sanitizeFileComponent(attackInfo.get('attackName', 'attack'))}_"
            f"idx{sanitizeFileComponent(datasetIndex)}"
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{fileStem}_original.png", originalBytes)
            archive.writestr(f"{fileStem}_adversarial.png", adversarialBytes)
            archive.writestr("metadata.json", json.dumps(metadata, indent=2))
        return buffer.getvalue(), f"{fileStem}.zip"

    def generateAttackImagesZip(self, attackInfo, reviewData, datasetClassNames=None):
        """Return a zip of every image pair for one attack as bytes, or None when there are no images."""
        zipBuffer = io.BytesIO()
        if self._writeAttackImagesZip(zipBuffer, attackInfo, reviewData, datasetClassNames) == 0:
            return None
        return zipBuffer.getvalue()

    @staticmethod
    def attackImagesZipFileName(attackInfo):
        displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
        safeDisplayName = sanitizeFileComponent(displayName)
        safeAttackName = sanitizeFileComponent(attackInfo.get("attackName", "attack"))
        return f"{safeDisplayName}_{safeAttackName}_all_images.zip"

    def _attackImagesExportDir(self, runId):
        return os.path.join(self._runDir(runId), "exports")

    def getAttackImagesExportPath(self, runId, attackInfo):
        """Path of this run's saved all-images zip for an attack, or None if it has not been exported."""
        exportPath = os.path.join(self._attackImagesExportDir(runId), self.attackImagesZipFileName(attackInfo))
        return exportPath if os.path.isfile(exportPath) else None

    def exportAttackImagesZip(self, runId, attackInfo, reviewData, datasetClassNames=None, progressCallback=None):
        """Write every image pair for one attack to a zip in the run's exports folder.

        Writes straight to disk (not memory) through a temporary file, so a failed export leaves nothing behind.
        progressCallback(done, total), if given, is called as pairs are written.
        Returns the zip's path, or None when there are no images to export.
        """
        exportDir = self._attackImagesExportDir(runId)
        os.makedirs(exportDir, exist_ok=True)
        exportPath = os.path.join(exportDir, self.attackImagesZipFileName(attackInfo))
        fd, tempPath = tempfile.mkstemp(dir=exportDir, suffix=".tmp")
        os.close(fd)
        try:
            if self._writeAttackImagesZip(tempPath, attackInfo, reviewData, datasetClassNames, progressCallback) == 0:
                return None
            os.replace(tempPath, exportPath)
            return exportPath
        finally:
            if os.path.exists(tempPath):
                os.remove(tempPath)

    def _writeAttackImagesZip(self, zipTarget, attackInfo, reviewData, datasetClassNames=None, progressCallback=None):
        # Write every image pair for one attack into zipTarget (a path or a file object); returns the pair count.
        if datasetClassNames is None:
            datasetClassNames = []
        
        if not isinstance(reviewData, dict):
            return 0
        
        retainedPairs = reviewData.get("pairs", [])
        if not isinstance(retainedPairs, list) or len(retainedPairs) == 0:
            return 0
        
        displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
        
        imageCount = 0
        
        with zipfile.ZipFile(zipTarget, mode="w", compression=zipfile.ZIP_DEFLATED) as zipFile:
            # Create a summary file with metadata
            summaryLines = [
                f"Attack Export Summary",
                f"=====================",
                f"",
                f"Display Name: {displayName}",
                f"Library: {attackInfo.get('attackLib', '')}",
                f"Attack Name: {attackInfo.get('attackName', '')}",
                f"Attack ID: {attackInfo.get('attackID', '')}",
                f"",
                f"Parameters:",
            ]
            
            attackParams = attackInfo.get("attackParams", {})
            if isinstance(attackParams, dict) and attackParams:
                for paramKey, paramValue in attackParams.items():
                    summaryLines.append(f"  {paramKey}: {paramValue}")
            else:
                summaryLines.append("  None")
            
            summaryLines.extend([
                f"",
                f"Total Image Pairs: {len(retainedPairs)}",
                f"",
                f"Images:",
            ])
            
            # Add all image pairs
            for sampleIndex, pair in enumerate(retainedPairs):
                if progressCallback and sampleIndex % 100 == 0:
                    progressCallback(sampleIndex, len(retainedPairs))
                originalImagePath = pair.get("originalImagePath")
                adversarialImagePath = pair.get("adversarialImagePath")
                
                # Try disk-based paths first, fall back to in-memory tensors
                if originalImagePath and adversarialImagePath:
                    originalPngBytes = loadPngAsBytes(originalImagePath)
                    adversarialPngBytes = loadPngAsBytes(adversarialImagePath)
                else:
                    # Backward compatibility: load from in-memory tensors
                    originalImage = pair.get("originalImage")
                    adversarialImage = pair.get("adversarialImage")
                    
                    if isinstance(originalImage, torch.Tensor) and isinstance(adversarialImage, torch.Tensor):
                        try:
                            origArray = originalImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                            origUint8 = (origArray * 255.0).round().clip(0, 255).astype("uint8")
                            origImage = Image.fromarray(origUint8)
                            origBuffer = io.BytesIO()
                            origImage.save(origBuffer, format="PNG")
                            originalPngBytes = origBuffer.getvalue()
                            
                            advArray = adversarialImage.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                            advUint8 = (advArray * 255.0).round().clip(0, 255).astype("uint8")
                            advImage = Image.fromarray(advUint8)
                            advBuffer = io.BytesIO()
                            advImage.save(advBuffer, format="PNG")
                            adversarialPngBytes = advBuffer.getvalue()
                        except Exception:
                            continue
                    else:
                        continue
                
                if originalPngBytes is None or adversarialPngBytes is None:
                    continue
                
                groundTruth = int(pair.get("label", -1))
                cleanPrediction = int(pair.get("cleanPrediction", -1))
                adversarialPrediction = int(pair.get("adversarialPrediction", -1))
                datasetIndex = pair.get("datasetIndex", "?")
                attackSucceeded = bool(pair.get("attackSucceeded"))
                
                safeDatasetIndex = sanitizeFileComponent(datasetIndex)
                fileStem = f"sample_{sampleIndex+1:04d}_idx{safeDatasetIndex}"
                
                # Add images
                zipFile.writestr(f"images/{fileStem}_original.png", originalPngBytes)
                zipFile.writestr(f"images/{fileStem}_adversarial.png", adversarialPngBytes)
                
                # Add metadata for this pair
                pairMetadata = {
                    "sampleIndex": sampleIndex + 1,
                    "datasetIndex": datasetIndex,
                    "groundTruth": {
                        "index": groundTruth,
                        "name": _className(groundTruth, datasetClassNames),
                    },
                    "cleanPrediction": {
                        "index": cleanPrediction,
                        "name": _className(cleanPrediction, datasetClassNames),
                    },
                    "adversarialPrediction": {
                        "index": adversarialPrediction,
                        "name": _className(adversarialPrediction, datasetClassNames),
                    },
                    "attackSucceeded": attackSucceeded,
                }
                zipFile.writestr(f"metadata/{fileStem}_metadata.json", json.dumps(pairMetadata, indent=2))
                
                # Update summary
                summaryLines.append(
                    f"  {sampleIndex+1}. Dataset #{datasetIndex} - {'Success' if attackSucceeded else 'Not successful'}"
                )
                imageCount += 1
            
            # Write summary to ZIP
            zipFile.writestr("SUMMARY.txt", "\n".join(summaryLines))
        if progressCallback:
            progressCallback(len(retainedPairs), len(retainedPairs))
        
        return imageCount

    @staticmethod
    def createAttackSignature(attackInfo):
        """Create a hash signature for an attack configuration."""
        signaturePayload = {
            "attackLib": attackInfo.get("attackLib"),
            "attackName": attackInfo.get("attackName"),
            "attackParams": attackInfo.get("attackParams", {}),
            "displayName": attackInfo.get("displayName"),
        }
        payloadText = json.dumps(signaturePayload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payloadText.encode("utf-8")).hexdigest()

    @staticmethod
    def createDatasetIndicesSignature(datasetIndices):
        """Create a hash signature for dataset indices."""
        if not isinstance(datasetIndices, list):
            return ""
        payloadText = json.dumps(datasetIndices, separators=(",", ":"))
        return hashlib.sha256(payloadText.encode("utf-8")).hexdigest()

    @staticmethod
    def findAttackResultById(attackResults, attackID):
        """Find an attack result by its ID."""
        attacks = attackResults.get("attacks", []) if isinstance(attackResults, dict) else []
        for result in attacks:
            if result.get("attackID") == attackID:
                return result
        return None


# Backward compatibility: alias for existing code
ConfigManager = StorageManager
