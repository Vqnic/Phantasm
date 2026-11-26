import io
import json
import os
import re
import shutil
import zipfile
import hashlib

import numpy as np
import torch
from PIL import Image


class StorageManager:
    PROJECT_NAME_PATTERN = re.compile(r"[A-Za-z0-9]+\Z")

    def __init__(self):
        self.dataPath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        os.makedirs(self.dataPath, exist_ok=True)
        self.projectName = None
        self.config = self._emptyConfig()

        projects = self.getProjects()
        if projects:
            self.selectProject("defaultProject" if "defaultProject" in projects else projects[0])

    @staticmethod
    def _emptyConfig():
        return {"model": "", "attacks": [], "seed": None}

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

    def selectProject(self, projectName):
        self._validateProjectName(projectName)
        if projectName not in self.getProjects():
            raise ValueError(f"Project '{projectName}' does not exist")

        config = self.loadConfig(projectName)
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

        shutil.rmtree(os.path.join(self.dataPath, projectName))
        if self.projectName == projectName:
            self.projectName = None
            self.config = self._emptyConfig()
            remainingProjects = self.getProjects()
            if remainingProjects:
                nextProject = "defaultProject" if "defaultProject" in remainingProjects else remainingProjects[0]
                self.selectProject(nextProject)

    def saveConfig(self):
        if self.projectName is None:
            raise ValueError("Select a project before saving settings")
        if not isinstance(self.config, dict) or not isinstance(self.config.get("attacks"), list):
            raise ValueError("Config must contain an attacks list")

        attacksPath = os.path.join(self.dataPath, self.projectName, "attackConfig.json")
        with open(attacksPath, "w", encoding="utf-8") as file:
            json.dump(self.config, file, indent=4)

    def getAttacks(self):
        return self.config["attacks"]

    def getSeed(self):
        """Get the project's random seed. Returns None if not set."""
        return self.config.get("seed")

    def setSeed(self, seed):
        """Set the project's random seed. Use None to clear it."""
        if seed is not None and not isinstance(seed, int):
            raise ValueError("Seed must be an integer or None")
        self.config["seed"] = seed

    def generateRandomSeed(self):
        """Generate a new random seed and set it."""
        import random
        newSeed = random.randint(0, 2**31 - 1)
        self.setSeed(newSeed)
        return newSeed

    def clearSeed(self):
        """Clear the project's seed."""
        self.setSeed(None)

    def addAttack(self, attackLib, attackName, attackParams=None, displayName=None):
        if attackParams is None:
            attackParams = {}
        if not isinstance(attackParams, dict):
            raise ValueError("Attack parameters must be an object")

        attacks = self.getAttacks()
        attack = {
            "attackID": max((item.get("attackID", -1) for item in attacks), default=-1) + 1,
            "attackLib": attackLib,
            "attackName": attackName,
            "attackParams": attackParams,
            "displayName": displayName or f"{attackLib} {attackName}",
        }
        attacks.append(attack)
        return attack

    def deleteAttack(self, attackID):
        attacks = self.getAttacks()
        attacks[:] = [attack for attack in attacks if attack.get("attackID") != attackID]

    def isSaved(self):
        if self.projectName is None:
            return False
        
        try:
            savedConfig = self.loadConfig(self.projectName)
            return savedConfig == self.config
        except (OSError, ValueError):
            return False

    def _getAttackImageDir(self, attackID):
        """Private helper to construct the path to an attack's image directory."""
        baseDir = os.path.join(os.getcwd(), "temp", "attack_images", self.projectName)
        return os.path.join(baseDir, str(attackID))

    def initializeAttackImageDir(self, attackID):
        """Create and return the directory for storing attack images."""
        attackDir = self._getAttackImageDir(attackID)
        os.makedirs(attackDir, exist_ok=True)
        return attackDir

    @staticmethod
    def saveTensorAsPng(tensor, filePath):
        try:
            imageArray = tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            imageUint8 = (imageArray * 255.0).round().clip(0, 255).astype("uint8")
            image = Image.fromarray(imageUint8)
            image.save(filePath)
            return filePath
        except Exception as e:
            print(f"Error saving PNG: {e}")
            return None

    @staticmethod
    def loadPngAsTensor(filePath):
        try:
            image = Image.open(filePath)
            imageArray = np.array(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(imageArray).permute(2, 0, 1)
            return tensor
        except Exception as e:
            print(f"Error loading PNG: {e}")
            return None

    def cleanupAttackImages(self, attackID=None):
        if attackID is None:
            # Clean all images for the project
            baseDir = os.path.join(os.getcwd(), "temp", "attack_images", self.projectName)
            if os.path.exists(baseDir):
                try:
                    shutil.rmtree(baseDir)
                except Exception as e:
                    print(f"Error cleaning up attack images: {e}")
        else:
            # Clean images for a specific attack
            attackDir = self._getAttackImageDir(attackID)
            if os.path.exists(attackDir):
                try:
                    shutil.rmtree(attackDir)
                except Exception as e:
                    print(f"Error cleaning up attack images for {attackID}: {e}")

    def generateAttackImagesZip(self, attackInfo, reviewData, datasetClassNames=None):
        if datasetClassNames is None:
            datasetClassNames = []
        
        if not isinstance(reviewData, dict):
            return None
        
        retainedPairs = reviewData.get("pairs", [])
        if not isinstance(retainedPairs, list) or len(retainedPairs) == 0:
            return None
        
        def sanitizeFileComponent(value):
            text = str(value)
            allowed = []
            for char in text:
                if char.isalnum() or char in ("-", "_"):
                    allowed.append(char)
                elif char in (" ", "."):
                    allowed.append("_")
            sanitized = "".join(allowed).strip("_")
            return sanitized or "attack"
        
        def loadPngAsBytes(filePath):
            try:
                with open(filePath, "rb") as f:
                    return f.read()
            except Exception:
                return None
        
        displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
        safeAttackName = sanitizeFileComponent(attackInfo.get("attackName", "attack"))
        safeDisplayName = sanitizeFileComponent(displayName)
        
        zipBuffer = io.BytesIO()
        imageCount = 0
        
        with zipfile.ZipFile(zipBuffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zipFile:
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
                
                def className(classIndex):
                    if 0 <= classIndex < len(datasetClassNames):
                        return datasetClassNames[classIndex]
                    return f"Unknown ({classIndex})"
                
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
                        "name": className(groundTruth),
                    },
                    "cleanPrediction": {
                        "index": cleanPrediction,
                        "name": className(cleanPrediction),
                    },
                    "adversarialPrediction": {
                        "index": adversarialPrediction,
                        "name": className(adversarialPrediction),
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
        
        if imageCount == 0:
            return None
        
        zipBuffer.seek(0)
        return zipBuffer.getvalue()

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
