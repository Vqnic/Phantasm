# Results page: the results of the run being viewed and the images it generated.
import streamlit as st

from src.ui import common, resultsDisplay, state
from src.ui.imageReview import getAttackReviewAvailability, reviewGeneratedImagesDialog

TIPS = [
    "These are the results of the project's latest run, or of the previous run chosen on the Projects page.",
    "Every completed run is saved automatically. Find older runs under Previous Runs on the Projects page.",
    "Each attack's generated images can be reviewed and exported as image pairs for adversarial training.",
]


def render():
    st.title("Run Results")
    if not state.getProject().projectName:
        common.showNoProjectMessage()
        return
    common.showReadOnlyBanner()

    results = st.session_state.get("attackResults")
    if not results:
        st.info("No results yet. Run attacks from the bar at the bottom.")
        return
    resultsDisplay.displayResults(results)
    renderGeneratedImages()

    # The full record of what the run used (weights, preprocessing, software, hardware) goes last.
    st.divider()
    resultsDisplay.displayRunProvenance((results.get("evaluationContext") or {}).get("provenance"))


def renderGeneratedImages():
    reviewable = []
    for attackInfo in state.getDisplayedAttacks():
        canReview, reviewData, _ = getAttackReviewAvailability(attackInfo)
        if canReview:
            reviewable.append((attackInfo, reviewData))
    if not reviewable:
        return

    st.subheader("Adversarial Images")
    for attackInfo, reviewData in reviewable:
        displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")
        with st.expander(f"{displayName}: Review Generated Images", expanded=False):
            reviewGeneratedImagesDialog(attackInfo, reviewData)


# Streamlit runs this file as "__main__" when the page is opened; gui.py imports it only for TIPS.
if __name__ == "__main__":
    render()
