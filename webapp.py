import hashlib
import os

import streamlit as st

import torch
import plotly.graph_objects as go

import attacker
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


def formatAttackParamLabel(paramName):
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


def runAttacksAndGenerateResults(status_placeholder):
    # Run all configured attacks and evaluate model robustness.
    dataLoader = st.session_state.get("loadedDataLoader")
    attacks = attackConfig.getAttacks()
    model = st.session_state.get("loadedModel")
    normalization = st.session_state.get("modelNormalization")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if not attacks:
        st.toast("No attacks configured. Add attacks before running.", icon="⚠️")
        return
    
    results = {"cleanAccuracy": 0, "attacks": []}
    
    try:
        with status_placeholder.container():
            with st.status("Running attacks...", expanded=False) as status:
                # Evaluate clean accuracy
                st.write("Evaluating clean accuracy...")
                cleanAccuracy = attacker.evaluateCleanAccuracy(model, dataLoader, normalization, device)
                results["cleanAccuracy"] = cleanAccuracy
                st.write(f"✓ Clean accuracy: {cleanAccuracy:.2%}")
                
                # Run each attack
                for index, attack in enumerate(attacks):
                    attack_label = f"{attack['attackLib']} {attack['attackName']}"
                    st.write(f"Running {attack_label}...")
                    
                    try:
                        advExamples = attacker.runAttack(model, dataLoader, attack, normalization, device)
                        outcome = attacker.evaluateAttackOutcome(model, dataLoader, advExamples, normalization, device)
                        
                        results["attacks"].append({
                            "attackLib": attack["attackLib"],
                            "attackName": attack["attackName"],
                            "displayName": attack.get("displayName"),
                            **outcome,
                        })
                        st.write(f"✓ {attack_label} complete")
                    except Exception as error:
                        st.write(f"✗ {attack_label} failed: {str(error)}")
                
                status.update(label="Attacks complete!", state="complete")
        
        st.session_state.attackResults = results
        st.toast(f"✓ Completed {len(results['attacks'])} of {len(attacks)} attacks", icon="✅")
        st.rerun()
    
    except Exception as error:
        st.error(f"Error during attack execution: {str(error)}")


def buildDonutFigure(results):
    # One row of donuts: baseline (clean) plus one donut per attack.
    cleanAccuracy = results.get("cleanAccuracy", 0)
    attacks = results.get("attacks", [])
    
    if not attacks:
        return None
    
    # Use total samples from first attack to infer clean accuracy metrics
    total = attacks[0].get("total", 1)
    cleanCorrect = int(cleanAccuracy * total)
    
    panels = [("Baseline (Clean)", cleanCorrect, total)]
    panels += [
        (a.get("displayName", f"{a['attackLib']}<br>{a['attackName']}"), a["advCorrect"], a["total"]) for a in attacks
    ]

    donut_width = 0.18
    gap = 0.005
    fig = go.Figure()
    annotations = []
    for index, (title, correct, total) in enumerate(panels):
        start = index * (donut_width + gap)
        fig.add_trace(
            go.Pie(
                labels=["Classified", "Misclassified"],
                values=[correct, total - correct],
                hole=0.65,
                marker=dict(colors=["#22c55e", "#ef4444"]),
                sort=False,
                domain=dict(x=[start, start + donut_width], y=[0.2, 0.8]),
                textinfo="percent",
                showlegend=index == 0,
            )
        )
        annotations.append(
            dict(text=title, x=start + donut_width / 2, y=0.5, showarrow=False, font=dict(size=12), xanchor="center", yanchor="middle")
        )
    fig.update_layout(
        annotations=annotations,
        margin=dict(t=15, b=15, l=0, r=15),
        height=280,
    )
    return fig


def displayDonutResults(attacks):
    # Display only the classification breakdown donuts.
    st.subheader("Classification Breakdown")
    st.plotly_chart(buildDonutFigure(attacks), use_container_width=True, config={"displayModeBar": False})


def displayResults(results):
    # Display only the attack accuracy comparison graph.
    cleanAccuracy = results.get("cleanAccuracy", 0)
    attacks = results.get("attacks", [])
    
    if not attacks:
        st.warning("No attacks completed successfully. Check error messages above.")
        return
    
    # Check if any attack is missing 'cleanCorrect' field, indicating older results
    if any("cleanCorrect" not in a for a in attacks):
        st.info("These results are from an older run. Click Run Attacks again to refresh them.")
        return
    
    # Pool of bright colors for each attack
    bright_colors = [
        "#ef4444",  # Bright Red
        "#45B7D1",  # Bright Blue
        "#FFA07A",  # Light Salmon
        "#F7DC6F",  # Bright Yellow
        "#BB8FCE",  # Bright Purple
        "#A8E6CF",  # Light Green
    ]
    
    attackLabels = [a.get("displayName", f"{a['attackLib']}<br>{a['attackName']}") for a in attacks]
    
    accuracies = [cleanAccuracy] + [a["robustAccuracy"] for a in attacks]
    # Green for clean, then cycle through bright colors for each attack
    bar_colors = ["#22c55e"] + [bright_colors[i % len(bright_colors)] for i in range(len(attacks))]
    
    fig = go.Figure(
        go.Bar(
            x=["Clean"] + attackLabels,
            y=accuracies,
            marker_color=bar_colors,
            text=[f"{value * 100:.1f}%" for value in accuracies],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Accuracy Across Attacks",
        yaxis=dict(title="Accuracy", range=[0, 1.1], tickformat=".0%"),
    )
    st.plotly_chart(fig, use_container_width=True)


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
    
    displayName = ""
    col1, col2 = st.columns(2)
    
    with col1:
        displayName = st.text_input(
            "Display Name",
            max_chars=15,
            placeholder="e.g., My Attack"
        )
    
    with col2:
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
        # Validate displayName: alphanumeric only, max 15 chars
        if displayName and not displayName.replace(" ", "").isalnum():
            st.error("Display Name must contain only alphanumeric characters and spaces.")
        else:
            attackConfig.addAttack(library, attackName, attackParams, displayName if displayName else None)
            st.rerun()

with st.sidebar:
    st.header("Adversarial Attack Configurator")
    st.text("A playground for testing adversarial attacks!")
    
    # Track if attacks are running (will be set to True when status box is visible)
    attacks_running = st.session_state.get("attacks_running", False)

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

            selectedProject = st.selectbox("Project", projects, key="selected_project", disabled=attacks_running)
            if selectedProject != attackConfig.projectName:
                attackConfig.selectProject(selectedProject)
        else:
            st.info("Add a project to start configuring attacks.")

        if st.button("Create Project", key="open_add_project", use_container_width=True, disabled=attacks_running):
            addProjectDialog()
        if attackConfig.projectName and st.button(":green[Save Project]", key="save_project", use_container_width=True, disabled=attacks_running):
            try:
                attackConfig.saveConfig()
            except OSError as error:
                st.error(str(error))
            else:
                st.toast(":green[Saved to project!]", icon="👍", duration=2)
        if projects and st.button(":red[Delete Project]", key="delete_project", use_container_width=True, disabled=attacks_running):
            confirmDeleteProject(selectedProject)

    st.divider()
    st.subheader("PyTorch Model")
    with st.container(border=True):
        if attackConfig.projectName:
            currentModel = attackConfig.config.get("model", "")
            if currentModel:
                st.write(f"Current model: `{currentModel}`")
                if st.button("Change Model", key="change_pytorch_model", use_container_width=True, disabled=attacks_running):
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
                if st.button("Load Pretrained CIFAR-10 ResNet-18", key="load_pretrained_resnet18", use_container_width=True, disabled=attacks_running):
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
                        st.session_state.loadedModel = loadedPretrained["model"]
                        st.session_state.modelNormalization = loadedPretrained["normalization"]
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
            disabled=attacks_running,
        )  # Will let them select a predefined dataset to use for the attacks. (temporarily only cifar-10)

        if st.button("Load Dataset", key="load_dataset", use_container_width=True, disabled=attacks_running):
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

st.title("Attack List")

col1, col2, col_status = st.columns([0.5, 0.5, 2])

with col1:
    if attackConfig.projectName and st.button("Add Attack", use_container_width=True, key="add_attack_btn", disabled=st.session_state.get("attacks_running", False)):
        addAttack()
with col2:
    if attacks and st.button(":blue[Run Attacks]", use_container_width=True, key="run_attacks_btn"):
        if not attackConfig.projectName:
            st.toast(":red[Select a project first.]", icon="⚠️")
        elif not attackConfig.config.get("model"):
            st.toast(":red[Select a model first.]", icon="⚠️")
        elif not st.session_state.get("loadedModel"):
            st.toast(":red[Load the model by clicking the load button.]", icon="⚠️")
        elif not st.session_state.get("loadedDataLoader"):
            st.toast(":red[Load a dataset first.]", icon="⚠️")
        elif not attackConfig.isSaved():
            st.toast(":red[Save your configuration first by clicking 'Save Project'.]", icon="⚠️")
        else:
            st.session_state.attacks_running = True
            st.rerun()

# Status box on the right
with col_status:
    if st.session_state.get("attacks_running", False):
        st.session_state.attacks_running = False
        status_placeholder = st.empty()
        runAttacksAndGenerateResults(status_placeholder)

with st.container():
    # Attack Configs
    attackDisplay = st.container(height=500, border=False)
    with attackDisplay:
        if(len(attacks) > 0):
            for rowStart in range(0, len(attacks), 5):
                rowAttacks = attacks[rowStart:rowStart + 5]
                attackColumns = st.columns(5, gap="medium")
                for index, attackInfo in enumerate(rowAttacks):
                    with attackColumns[index]:
                        with st.container(border=True):
                            displayName = attackInfo.get('displayName', f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
                            st.markdown(f"### {displayName}")
                            with st.container(height=260):
                                st.markdown(f"**Library:** {attackInfo.get('attackLib', '')}")
                                st.markdown(f"**Attack Name:** {attackInfo.get('attackName', '')}")
                                st.markdown("**Parameters**")

                                attackParams = attackInfo.get("attackParams", {})
                                if isinstance(attackParams, dict) and attackParams:
                                    for paramKey, paramValue in attackParams.items():
                                        label = formatAttackParamLabel(str(paramKey))
                                        st.markdown(f"- **{label}:** {paramValue}")
                                else:
                                    st.caption("No parameters configured")

                            if st.button(
                                ":red[Delete Attack]",
                                key=f"delete_{attackInfo['attackID']}",
                                use_container_width=True,
                                disabled=st.session_state.get("attacks_running", False),
                            ):
                                attackConfig.deleteAttack(attackInfo["attackID"])
                                st.rerun()
        else:
            st.text(f"You haven't added any attacks yet!") #For when there's nothing

    # Results will go here and some nice graphs :)
    results = st.session_state.get("attackResults")
    
    if results:
        attacks_list = results.get("attacks", [])
        if attacks_list:
            displayDonutResults(results)
    
    if results:
        displayResults(results)
