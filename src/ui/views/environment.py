# Environment page: the dataset, model, test size and random seed a run uses.
import streamlit as st

from src.resources import catalog, datasets
from src.ui import common, state

TEST_SIZES = ["Quick Test - 100 images", "Full Test - All images"]

TIPS = [
    "Pick a dataset first: the model list only shows models with weights for it.",
    "Datasets marked 'provided locally' need their files placed by hand before they can run.",
    "Quick Test uses the first 100 images, which is good for checking a setup before a full run.",
    "Enable the seed to make runs repeatable. When disabled, randomized attacks vary from run to run.",
]


def render():
    # "Configured" while a previous run is being viewed (read-only), "Configure" while it can be edited.
    st.title("Configured Environment" if state.isReadOnly() else "Configure Environment")
    project = state.getProject()
    if not project.projectName:
        common.showNoProjectMessage()
        return
    common.showReadOnlyBanner()

    viewing = state.getViewingSnapshot()
    config = state.getDisplayedConfig()
    # Read-only controls get their own keys so they never overwrite the live project's widget state.
    keyPrefix = f"snapshot_{viewing['runId']}_" if viewing else ""
    disabled = viewing is not None or state.isRunning()

    # One section per row, in the order a run is set up.
    datasetName = renderDataset(config, keyPrefix, disabled)
    renderTestSize(config, keyPrefix, disabled)
    renderModel(config, datasetName, keyPrefix, disabled)
    if viewing:
        renderSavedSeed(config.get("seed"))
    else:
        renderSeed()


def renderDataset(config, keyPrefix, disabled):
    project = state.getProject()
    with st.container(border=True):
        st.subheader("Dataset")
        datasetNames = datasets.getDatasetNames()
        configuredDataset = config.get("dataset")
        selectedDataset = st.selectbox(
            "Select Dataset",
            options=datasetNames,
            index=datasetNames.index(configuredDataset) if configuredDataset in datasetNames else None,
            placeholder="Select a dataset",
            key=f"{keyPrefix}selected_dataset_{project.projectName}",
            disabled=disabled,
        )
        if not keyPrefix and selectedDataset is not None and selectedDataset != configuredDataset:
            project.setDataset(selectedDataset)
        if configuredDataset and configuredDataset not in datasetNames:
            st.warning(f"Saved dataset '{configuredDataset}' is unavailable. Select another dataset.")
        datasetSpec = catalog.getDatasetSpec(selectedDataset) if selectedDataset else None
        if datasetSpec:
            st.caption(
                f"{datasetSpec.get('description', selectedDataset)} | "
                f"Classes: {datasetSpec['classes']} | Images: {datasetSpec['count']:,}"
            )
            localDatasetProblem = state.getDatasetProblem(selectedDataset)
            if localDatasetProblem:
                st.info(localDatasetProblem)
    return selectedDataset


def renderModel(config, datasetName, keyPrefix, disabled):
    project = state.getProject()
    with st.container(border=True):
        st.subheader("Model")
        if not datasetName:
            st.info("Select a dataset before choosing a model.")
            return
        modelNames = catalog.getModelNamesForDataset(datasetName)
        if not modelNames:
            st.warning(f"No models have weights for {datasetName}.")
            return
        currentModel = config.get("model", "")
        selectedModelName = st.selectbox(
            "Select Model",
            options=modelNames,
            index=modelNames.index(currentModel) if currentModel in modelNames else None,
            placeholder="Select a model",
            key=f"{keyPrefix}selected_model_{project.projectName}_{datasetName}",
            disabled=disabled,
        )
        if not selectedModelName:
            return
        if not keyPrefix and selectedModelName != currentModel:
            project.setModel(selectedModelName)

        selectedModelSpec = catalog.getModelSpec(selectedModelName, datasetName)
        selectedNormalization = catalog.getNormalization(selectedModelSpec)
        normalizationText = (
            f"mean {selectedNormalization['mean']}, std {selectedNormalization['std']}"
            if selectedNormalization
            else "none (raw [0, 1] pixels)"
        )
        st.caption(
            f"{catalog.getModelDescription(selectedModelName)} (weights for {datasetName})\n\n"
            f"Input shape: {tuple(selectedModelSpec['input_shape'])} | "
            f"Classes: {selectedModelSpec['num_classes']} | Normalization: {normalizationText}"
        )
        compatibilityProblem = catalog.checkCompatibility(selectedModelName, datasetName)
        if compatibilityProblem:
            st.warning(compatibilityProblem)
        else:
            st.warning(
                f"Images size will be {tuple(selectedModelSpec['input_shape'])} "
                f"to ensure compatibility between {datasetName} and {selectedModelName}."
            )


def renderTestSize(config, keyPrefix, disabled):
    project = state.getProject()
    with st.container(border=True):
        st.subheader("Test Size")
        testSizeOption = st.radio(
            "Test Size",
            options=TEST_SIZES,
            index=1 if config.get("testSize") == TEST_SIZES[1] else 0,
            key=f"{keyPrefix}dataset_test_size_{project.projectName}",
            disabled=disabled,
            label_visibility="collapsed",
        )
        if not keyPrefix and testSizeOption != config.get("testSize"):
            project.setTestSize(testSizeOption)


def renderSavedSeed(seed):
    with st.container(border=True):
        st.subheader("Random Seed")
        if seed is not None:
            st.info(f"Seed :green[enabled] and locked to: {seed}")
        else:
            st.info("Seed :red[disabled] and randomization will vary each run")


def renderSeed():
    project = state.getProject()
    running = state.isRunning()
    with st.container(border=True):
        st.subheader("Random Seed")
        currentSeed = project.getSeed()
        seedEnabled = currentSeed is not None
        seedKey = f"seed_text_input_{project.projectName}"
        pendingSeed = st.session_state.pop("pendingSeedInput", None)
        if pendingSeed is not None:
            st.session_state[seedKey] = pendingSeed
        elif seedKey not in st.session_state:
            st.session_state[seedKey] = str(currentSeed) if currentSeed is not None else ""

        if currentSeed is not None:
            st.info(f"Seed :green[enabled] and locked to: {currentSeed}")
            if st.button("Disable Seed", key="disable_seed", width="stretch", disabled=running):
                project.clearSeed()
                st.session_state[seedKey] = ""
                st.session_state.pop("seedInputError", None)
                st.toast("Seed disabled", icon="🔓")
                st.rerun()
        else:
            st.info("Seed :red[disabled] and randomization will vary each run")
            if st.button("Enable Seed", key="enable_seed", width="stretch", disabled=running):
                newSeed = project.generateRandomSeed()
                st.session_state[seedKey] = str(newSeed)
                st.session_state.pop("seedInputError", None)
                st.toast(f"Seed enabled: {newSeed}", icon="✅")
                st.rerun()

        st.write("**Enter or randomize seed:**")
        seedInputCol, randomizeCol = st.columns([3, 1])
        with seedInputCol:
            st.text_input(
                "Seed value",
                disabled=not seedEnabled or running,
                key=seedKey,
                label_visibility="collapsed",
                placeholder="Specify a numerical seed here.",
                on_change=applySeedInput,
                args=(seedKey,),
            )
        with randomizeCol:
            if st.button(
                "🎲", key="randomize_seed", width="stretch",
                disabled=not seedEnabled or running, help="Generate random seed",
            ):
                newSeed = project.generateRandomSeed()
                st.session_state.pendingSeedInput = str(newSeed)
                st.session_state.pop("seedInputError", None)
                st.toast(f"Randomized to {newSeed}", icon="🎲")
                st.rerun()
        if st.session_state.get("seedInputError"):
            st.error(st.session_state.seedInputError)


def applySeedInput(key):
    try:
        seed = int(st.session_state[key])
        if not 0 <= seed <= 2**31 - 1:
            raise ValueError("Seed must be between 0 and 2147483647")
        state.getProject().setSeed(seed)
    except (ValueError, OSError) as error:
        st.session_state["seedInputError"] = str(error)
    else:
        st.session_state.pop("seedInputError", None)


# Streamlit runs this file as "__main__" when the page is opened; gui.py imports it only for TIPS.
if __name__ == "__main__":
    render()
