import hashlib

import streamlit as st #For the webapp

import torch # Using pytorch models

from autoattack import AutoAttack # Our various attack libraries 
import art.attacks
import foolbox
import cleverhans

import configManager
import validationUtils

st.set_page_config(layout="wide")

if "configManager" not in st.session_state:
    st.session_state.configManager = configManager.ConfigManager()

attackConfig = st.session_state.configManager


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
            libraryOptions = ("FGSM", "PGSD") # Attacks offered by cleverhans
        #case "AutoAttack":
        #    libraryOptions = ("example attack", "example attack") # Attacks offered by autoattack
        case "Foolbox":
            libraryOptions = ("FGSM", "PGSD") # Attacks offered by foolbox
        case "ART":
            libraryOptions = ("FGSM", "PGSD") # Attacks offered by ART

    if library : # Only let them actually pick this out if they already specified the library
        attackName = st.selectbox(
            "Attack Name",
            libraryOptions,
            index=None,
            placeholder="Specify attack name"
        )

    # TODO: I will add parameters specific for the attacks.

    if st.button("Submit") and library and attackName:
        attackConfig.addAttack(library, attackName)
        st.rerun()

with st.sidebar:
    st.header("Adversarial Attack Configurator")
    st.text("This is a work in progress, but you can add attacks and save them to a file!")

    pendingProject = st.session_state.pop("pending_project", None)
    if pendingProject:
        st.session_state.selected_project = pendingProject

    projects = attackConfig.getProjects()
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

        addColumn, saveColumn, deleteColumn = st.columns(3)
        if addColumn.button("Create Project", key="open_add_project"):
            addProjectDialog()
        if projects and deleteColumn.button(":red[Delete Project]", key="delete_project"):
            confirmDeleteProject(selectedProject)
        if attackConfig.projectName and saveColumn.button(":green[Save Project]", key="save_project"):
            try:
                attackConfig.saveConfig()
            except OSError as error:
                st.error(str(error))
            else:
                st.toast(":green[Saved to project!]", icon="👍", duration=2)

    modelColumn, datasetColumn = st.columns(2)
    with modelColumn.container(border=True, height=300):
        st.subheader("PyTorch Model")
        if attackConfig.projectName:
            currentModel = attackConfig.config.get("model", "")
            if currentModel:
                st.write(f"Current model: `{currentModel}`")
                if st.button("Change Model", key="change_pytorch_model"):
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
                        st.rerun()
            else:
                st.write(":red[No model selected.]")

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
                        st.toast(f":green[Selected {modelName} for this project!]", icon="👍", duration=2)
                        st.rerun()
                elif st.session_state.get("model_upload_error"):
                    st.error(st.session_state.model_upload_error)
        else:
            st.info("Select or create a project before choosing a model.")

    datasetColumn.selectbox("Select Dataset", options=["CIFAR-10"])  # Will let them select a predefined dataset to use for the attacks. (temporarily only cifar-10)

    attacks = attackConfig.getAttacks()
    if attackConfig.projectName and st.button("Add Attack"):
        addAttack()
    if attacks and st.button(":blue[Run Attacks]"):
        st.toast(":red[WIP, not added yet!]", icon="😬", duration=2)

st.title("Adversarial Attack Configurator")
with st.container(horizontal=True):
    # Attack Configs
    attackDisplay = st.container(height=500, border=False)
    with attackDisplay:
        if(len(attacks) > 0):
            attacksDisplay = st.columns(len(attacks), border=True)
            for col, attackInfo in zip(attacksDisplay, attacks):
                col.write(f"**Library**: {attackInfo['attackLib']}")
                col.write(f"**Attack Name**: {attackInfo['attackName']}")
                col.write(f"Attack info and parameters will go here")
                if col.button(f":red[Delete Attack]", key=f"delete_{attackInfo['attackID']}"):
                    attackConfig.deleteAttack(attackInfo["attackID"])
                    st.rerun()
        else:
            st.text(f"You haven't added any attacks yet!") #For when there's nothing

    # Results will go here and some nice graphs :)
    with st.container(border=True, height=500):
        st.text(f"Results and graphs will go here from the models after it's run!")
