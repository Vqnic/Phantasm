"""Small text-formatting helpers used by more than one page."""


def formatAttackParamLabel(paramName):
    knownLabels = {
        "epsilon": "Epsilon",
        "stepSize": "Step Size",
        "iterations": "Iterations",
        "randomStart": "Random Start",
        "maxIterations": "Max Iterations",
        "learningRate": "Learning Rate",
        "confidence": "Confidence",
        "nbGrads": "Number of Gradients",
    }
    if paramName in knownLabels:
        return knownLabels[paramName]

    readableName = ""
    for index, char in enumerate(paramName.replace("_", " ")):
        if index > 0 and char.isupper() and readableName and readableName[-1].islower():
            readableName += " "
        readableName += char
    return readableName.strip().title() if readableName.strip() else str(paramName)


def formatAttackStatLabel(attackEntry):
    label = attackEntry.get("displayName") or f"{attackEntry.get('attackLib', '')} {attackEntry.get('attackName', '')}"
    return str(label).replace("<br>", " ").strip()


def formatStatInterval(interval):
    if interval is None:
        return "N/A"
    return f"[{interval[0] * 100:.1f}%, {interval[1] * 100:.1f}%]"


def formatStatPValue(pValue):
    if pValue < 0.0001:
        return "< 0.0001"
    return f"{pValue:.4f}"


def escapeMarkdown(text):
    return "".join("\\" + character if character in "\\`*_{}[]<>()#+-!|~" else character for character in str(text))


def formatTransformSteps(transformText):
    # "Compose(\n    A\n    B\n)" -> "A → B", so the pipeline fits on one caption line.
    lines = [line.strip() for line in str(transformText).splitlines() if line.strip()]
    if len(lines) >= 2 and lines[0].startswith("Compose(") and lines[-1] == ")":
        lines = lines[1:-1]
    return " → ".join(lines)
