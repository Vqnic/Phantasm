import hashlib
import os

import streamlit as st #For the webapp

import torch # Using pytorch models

from autoattack import AutoAttack # Our various attack libraries 
import art.attacks
import foolbox
import cleverhans

import configManager
import datasetUtils
import modelUtils
import validationUtils

st.set_page_config(layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        min-width: 420px;
        width: 420px;
    }
    [data-testid="stSidebar"] .stButton > button {
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "configManager" not in st.session_state:
    st.session_state.configManager = configManager.ConfigManager()

attackConfig = st.session_state.configManager


def _formatAttackParamLabel(paramName):
    knownLabels = {
        "epsilon": "Epsilon",
        "stepSize": "Step Size",
        "iterations": "Iterations",
    }
    if paramName in knownLabels:
        return knownLabels[paramName]

    readableName = ""
    for index, char in enumerate(paramName.replace("_", " ")):
        if index > 0 and char.isupper() and readableName and readableName[-1].islower():
            readableName += " "
        readableName += char
    return readableName.strip().title() if readableName.strip() else str(paramName)


@st.dialog("Add a new project")
def addProjectDialog():
    with st.form("add_project_form", clear_on_submit=True):
        projectName = st.text_input("Project name")
        submitted = st.form_submit_button("Create Project")

    if submitted:
        try:
            attackConfig.addProject(projectName)
            attackConfig.selectProject(projectName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.pending_project = projectName
            st.rerun()


@st.dialog("Delete project?")
def confirmDeleteProject(projectName):
    st.warning(f"Delete **{projectName}** and all of its saved files? This cannot be undone.")
    confirm, cancel = st.columns(2)
    if confirm.button(":red[Delete project]", key="confirm_delete_project"):
        try:
            attackConfig.deleteProject(projectName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.pending_project = attackConfig.projectName
            st.rerun()
    if cancel.button("Cancel", key="cancel_delete_project"):
        st.rerun()


# Specify Attack UI (huge wip, I was just testing out the dialog)
@st.dialog("Add an attack!")
def addAttack():
    st.write(f"Enter attack info here")
    library = st.selectbox(
        "Attack Library",
        ("CleverHans", "Foolbox", "ART"),
        index=None,
        placeholder="Specify attack library"
    )

    libraryOptions = () # Specific options for the attack depending on what they selected. 
    match(library):
        case "CleverHans":
            libraryOptions = ("FGSM", "PGD") # Attacks offered by cleverhans
        #case "AutoAttack":
        #    libraryOptions = ("example attack", "example attack") # Attacks offered by autoattack
        case "Foolbox":
            libraryOptions = ("FGSM", "PGD") # Attacks offered by foolbox
        case "ART":
            libraryOptions = ("FGSM", "PGD") # Attacks offered by ART

    attackName = None
    if library : # Only let them actually pick this out if they already specified the library
        attackName = st.selectbox(
            "Attack Name",
            libraryOptions,
            index=None,
            placeholder="Specify attack name"
        )

    attackParams = {}
    if attackName == "FGSM":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for FGSM."
        )
        attackParams["epsilon"] = float(epsilon)
    elif attackName == "PGD":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for PGD."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.4f",
            help="Step size used in each PGD iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=40,
            step=1,
            help="Number of PGD optimization steps."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
        })

    if st.button("Submit") and library and attackName:
        attackConfig.addAttack(library, attackName, attackParams)
        st.rerun()

with st.sidebar:
    st.header("Adversarial Attack Configurator")
    st.text("This is a work in progress, but you can add attacks and save them to a file!")

    pendingProject = st.session_state.pop("pending_project", None)
    if pendingProject:
        st.session_state.selected_project = pendingProject

    projects = attackConfig.getProjects()
    st.divider()
    st.subheader("Project Management")
    with st.container(border=True):
        if projects:
            selectedProject = st.session_state.get("selected_project")
            if selectedProject not in projects:
                selectedProject = attackConfig.projectName or projects[0]
                st.session_state.selected_project = selectedProject

            selectedProject = st.selectbox("Project", projects, key="selected_project")
            if selectedProject != attackConfig.projectName:
                attackConfig.selectProject(selectedProject)
        else:
            st.info("Add a project to start configuring attacks.")

        if st.button("Create Project", key="open_add_project", use_container_width=True):
            addProjectDialog()
        if attackConfig.projectName and st.button(":green[Save Project]", key="save_project", use_container_width=True):
            try:
                attackConfig.saveConfig()
            except OSError as error:
                st.error(str(error))
            else:
                st.toast(":green[Saved to project!]", icon="👍", duration=2)
        if projects and st.button(":red[Delete Project]", key="delete_project", use_container_width=True):
            confirmDeleteProject(selectedProject)

    st.divider()
    st.subheader("PyTorch Model")
    with st.container(border=True):
        if attackConfig.projectName:
            currentModel = attackConfig.config.get("model", "")
            if currentModel:
                st.write(f"Current model: `{currentModel}`")
                if st.button("Change Model", key="change_pytorch_model", use_container_width=True):
                    st.session_state.model_upload_version = (
                        st.session_state.get("model_upload_version", 0) + 1
                    )
                    attackConfig.config["model"] = ""
                    try:
                        attackConfig.saveConfig()
                    except OSError as error:
                        st.error(str(error))
                    else:
                        st.session_state.pop("processed_model_upload", None)
                        st.session_state.pop("model_upload_error", None)
                        st.session_state.pop("loaded_pretrained_model_info", None)
                        st.rerun()
            else:
                st.write(":red[No model selected.]")

            modelSourceOptions = ("Pretrained CIFAR-10 ResNet-18", "Upload Custom PyTorch Model")
            defaultModelSourceIndex = 0 if currentModel == modelUtils.PRETRAINED_MODEL_CONFIG_NAME else 1
            modelSource = st.radio(
                "Model Source",
                modelSourceOptions,
                index=defaultModelSourceIndex,
                key=f"model_source_{attackConfig.projectName}",
            )

            if modelSource == "Pretrained CIFAR-10 ResNet-18":
                st.caption(
                    "CIFAR-10 normalization for later inference: "
                    "mean [0.4914, 0.4822, 0.4465], std [0.2471, 0.2435, 0.2616]."
                )
                if st.button("Load Pretrained CIFAR-10 ResNet-18", key="load_pretrained_resnet18", use_container_width=True):
                    checkpointPath = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "data",
                        "pretrained_models",
                        "resnet18.pt",
                    )
                    try:
                        loadedPretrained = modelUtils.loadPretrainedCifar10Resnet18(
                            checkpointPath,
                            modelUtils.PRETRAINED_MODEL_SHA256,
                        )
                        attackConfig.config["model"] = modelUtils.PRETRAINED_MODEL_CONFIG_NAME
                        attackConfig.saveConfig()
                    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                        st.error(str(error))
                    else:
                        st.session_state.loaded_pretrained_model_info = loadedPretrained
                        st.session_state.pop("model_upload_error", None)
                        st.toast(":green[Loaded pretrained CIFAR-10 ResNet-18 on CPU.]", icon="✅", duration=2)
                        st.rerun()

                loadedPretrainedInfo = st.session_state.get("loaded_pretrained_model_info")
                if currentModel == modelUtils.PRETRAINED_MODEL_CONFIG_NAME and loadedPretrainedInfo:
                    outputShape = loadedPretrainedInfo.get("outputShape")
                    st.success(
                        "\n".join(
                            [
                                f"Selected model: {modelUtils.PRETRAINED_MODEL_DISPLAY_NAME}",
                                f"Checkpoint SHA-256: {loadedPretrainedInfo.get('checkpointSha256', 'Unknown')}",
                                f"CPU forward output shape: {outputShape}",
                            ]
                        )
                    )
                elif currentModel == modelUtils.PRETRAINED_MODEL_CONFIG_NAME:
                    st.info("Pretrained model is selected for this project. Click load to validate and cache it.")

            elif modelSource == "Upload Custom PyTorch Model":
                uploadVersion = st.session_state.get("model_upload_version", 0)
                uploadKey = f"pytorch_model_upload_{attackConfig.projectName}_{uploadVersion}"
                uploadedModel = st.file_uploader(
                    "PyTorch model file (.pt or .pth)",
                    type=["pt", "pth"],
                    key=uploadKey,
                )
                if uploadedModel is not None:
                    modelBytes = uploadedModel.getvalue()
                    uploadFingerprint = (
                        attackConfig.projectName,
                        uploadedModel.name,
                        hashlib.sha256(modelBytes).hexdigest(),
                    )
                    if st.session_state.get("processed_model_upload") != uploadFingerprint:
                        try:
                            validationUtils.validatePytorchModel(modelBytes)
                            modelName = attackConfig.saveModel(uploadedModel.name, modelBytes)
                            attackConfig.saveConfig()
                        except (OSError, ValueError) as error:
                            st.session_state.model_upload_error = str(error)
                        else:
                            st.session_state.pop("model_upload_error", None)
                            st.session_state["processed_model_upload"] = uploadFingerprint
                            st.session_state.pop("loaded_pretrained_model_info", None)
                            st.toast(f":green[Selected {modelName} for this project!]", icon="👍", duration=2)
                            st.rerun()
                    elif st.session_state.get("model_upload_error"):
                        st.error(st.session_state.model_upload_error)
        else:
            st.info("Select or create a project before choosing a model.")

    st.divider()
    st.subheader("Dataset Selection")
    with st.container(border=True):
        selectedDataset = st.selectbox(
            "Select Dataset",
            options=["CIFAR-10"],
        )  # Will let them select a predefined dataset to use for the attacks. (temporarily only cifar-10)

        if st.button("Load Dataset", key="load_dataset", use_container_width=True):
            if selectedDataset == "CIFAR-10":
                datasetsRoot = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "data",
                    "datasets",
                )
                try:
                    cifar10TestDataset, cifar10TestLoader = datasetUtils.loadCifar10TestLoader(datasetsRoot)
                except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                    st.error(str(error))
                else:
                    st.session_state.loadedDatasetName = "CIFAR-10"
                    st.session_state.loadedDataset = cifar10TestDataset
                    st.session_state.loadedDataLoader = cifar10TestLoader
                    st.session_state.loadedDatasetCount = len(cifar10TestDataset)
                    st.session_state.loadedDatasetClasses = len(cifar10TestDataset.classes)
                    sampleImage, _ = cifar10TestDataset[0]
                    st.session_state.loadedDatasetImageShape = tuple(sampleImage.shape)
                    st.toast(":green[CIFAR-10 loaded successfully.]", icon="✅", duration=2)

        if st.session_state.get("loadedDatasetName") == "CIFAR-10":
            imageCount = st.session_state.get("loadedDatasetCount", 0)
            classCount = st.session_state.get("loadedDatasetClasses", 0)
            imageShape = st.session_state.get("loadedDatasetImageShape", (3, 32, 32))
            channels = imageShape[0] if len(imageShape) == 3 else 0
            height = imageShape[1] if len(imageShape) == 3 else 0
            width = imageShape[2] if len(imageShape) == 3 else 0
            colorMode = "RGB" if channels == 3 else f"{channels} channels"

            st.success(
                "\n".join(
                    [
                        "Dataset loaded successfully",
                        f"Dataset name: {st.session_state.get('loadedDatasetName')}",
                        f"Number of test images: {imageCount}",
                        f"Number of classes: {classCount}",
                        f"Image dimensions: {height} x {width} pixels, {colorMode}",
                    ]
                )
            )

    attacks = attackConfig.getAttacks()
    st.divider()
    st.subheader("Attack Controls")
    with st.container(border=True):
        if attackConfig.projectName and st.button("Add Attack", use_container_width=True):
            addAttack()
        if attacks and st.button(":blue[Run Attacks]", use_container_width=True):
            st.toast(":red[WIP, not added yet!]", icon="😬", duration=2)

st.title("Adversarial Attack Configurator")
with st.container(horizontal=True):
    # Attack Configs
    attackDisplay = st.container(height=500, border=False)
    with attackDisplay:
        if(len(attacks) > 0):
            for rowStart in range(0, len(attacks), 3):
                rowAttacks = attacks[rowStart:rowStart + 3]
                attackColumns = st.columns(3, gap="medium")
                for index, attackInfo in enumerate(rowAttacks):
                    with attackColumns[index]:
                        with st.container(border=True):
                            with st.container(height=260):
                                st.markdown(f"**Library:** {attackInfo.get('attackLib', '')}")
                                st.markdown(f"**Attack Name:** {attackInfo.get('attackName', '')}")
                                st.markdown("**Parameters**")

                                attackParams = attackInfo.get("attackParams", {})
                                if isinstance(attackParams, dict) and attackParams:
                                    for paramKey, paramValue in attackParams.items():
                                        label = _formatAttackParamLabel(str(paramKey))
                                        st.markdown(f"- **{label}:** {paramValue}")
                                else:
                                    st.caption("No parameters configured")

                            if st.button(
                                ":red[Delete Attack]",
                                key=f"delete_{attackInfo['attackID']}",
                                use_container_width=True,
                            ):
                                attackConfig.deleteAttack(attackInfo["attackID"])
                                st.rerun()
        else:
            st.text(f"You haven't added any attacks yet!") #For when there's nothing

    # Results will go here and some nice graphs :)
    with st.container(border=True, height=500):
        st.text(f"Results and graphs will go here from the models after it's run!")
