import json
import os
import re
import shutil


class ConfigManager:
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
        return {"model": "", "attacks": []}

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
                and os.path.isfile(os.path.join(projectPath, "settings.json"))
            ):
                projects.append(name)
        return sorted(projects, key=str.casefold)

    def loadConfig(self, projectName=None):
        projectName = self.projectName if projectName is None else projectName
        if projectName is None:
            return self._emptyConfig()
        self._validateProjectName(projectName)

        settingsPath = os.path.join(self.dataPath, projectName, "settings.json")
        with open(settingsPath, "r", encoding="utf-8") as file:
            config = json.load(file)
        if not isinstance(config, dict) or not isinstance(config.get("attacks"), list):
            raise ValueError("Project settings must contain an attacks list")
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
            with open(os.path.join(projectPath, "settings.json"), "w", encoding="utf-8") as file:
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

        settingsPath = os.path.join(self.dataPath, self.projectName, "settings.json")
        with open(settingsPath, "w", encoding="utf-8") as file:
            json.dump(self.config, file, indent=4)

    def saveModel(self, fileName, modelBytes):
        if self.projectName is None:
            raise ValueError("Select a project before saving a model")

        extension = os.path.splitext(fileName)[1].lower()
        if extension not in {".pt", ".pth"}:
            raise ValueError("PyTorch model files must use the .pt or .pth extension")
        if not isinstance(modelBytes, bytes) or not modelBytes:
            raise ValueError("The selected model file is empty")

        projectPath = os.path.join(self.dataPath, self.projectName)
        modelName = f"model{extension}"
        modelPath = os.path.join(projectPath, modelName)
        with open(modelPath, "wb") as file:
            file.write(modelBytes)
        self.config["model"] = modelName
        return modelName

    def getAttacks(self):
        return self.config["attacks"]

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
        """Check if the current configuration matches what's saved on disk."""
        if self.projectName is None:
            return False
        
        try:
            savedConfig = self.loadConfig(self.projectName)
            return savedConfig == self.config
        except (OSError, ValueError):
            return False
