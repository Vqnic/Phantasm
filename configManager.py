import json
import os


class ConfigManager:
    def __init__(self):
        self.savePath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "save.json")
        self.config = self.loadConfig()

    def loadConfig(self):
        try:
            with open(self.savePath, "r", encoding="utf-8") as file:
                config = json.load(file)
            if not isinstance(config, dict) or not isinstance(config.get("attacks"), list):
                raise ValueError("Save file must contain an attacks list")
            return config
        except (OSError, ValueError):
            return {"attacks": []}

    def saveConfig(self):
        if not isinstance(self.config, dict) or not isinstance(self.config.get("attacks"), list):
            raise ValueError("Config must contain an attacks list")

        with open(self.savePath, "w", encoding="utf-8") as file:
            json.dump(self.config, file, indent=4)

    def getAttacks(self):
        return self.config["attacks"]

    def addAttack(self, attackLib, attackName, attackParams=None):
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
        }
        attacks.append(attack)
        return attack

    def deleteAttack(self, attackID):
        attacks = self.getAttacks()
        attacks[:] = [attack for attack in attacks if attack.get("attackID") != attackID]