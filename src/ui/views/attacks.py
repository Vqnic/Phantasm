# Attacks page: the attacks a run applies, each with its settings.
import streamlit as st

from src.ui import common, state
from src.ui.attackDialog import addAttack
from src.ui.formatting import formatAttackParamLabel

TIPS = [
    "Add each attack you want to compare. A run applies all of them to the same images.",
    "Give attacks short display names: they label every graph on the Results page.",
]


def render():
    project = state.getProject()
    readOnly = state.isReadOnly() or not project.projectName
    with st.container(horizontal=True, vertical_alignment="center"):
        # "Configured" while a previous run is being viewed (read-only), "Configure" while it can be edited.
        st.title("Configured Attacks" if state.isReadOnly() else "Configure Attacks", width="content")
        if not readOnly and st.button("Add Attack", key="add_attack_btn", disabled=state.isRunning()):
            addAttack()
    if not project.projectName:
        common.showNoProjectMessage()
        return
    common.showReadOnlyBanner()

    attacks = state.getDisplayedAttacks()
    if not attacks:
        st.text("This run has no attacks." if state.isReadOnly() else "You haven't added any attacks yet!")
    for attackInfo in attacks:
        renderAttack(attackInfo, state.isReadOnly())


def renderAttack(attackInfo, readOnly):
    # Configuration only: run times and results belong on the Results page.
    displayName = attackInfo.get("displayName", f"{attackInfo.get('attackLib', '')} {attackInfo.get('attackName', '')}")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"### {displayName}")
            st.space("stretch")
            if not readOnly and st.button(
                ":red[Delete Attack]",
                key=f"delete_{attackInfo['attackID']}",
                disabled=state.isRunning(),
            ):
                state.getProject().deleteAttack(attackInfo["attackID"])
                st.rerun()

        st.markdown(f"**Library:** {attackInfo.get('attackLib', '')}")
        st.markdown(f"**Attack Name:** {attackInfo.get('attackName', '')}")
        attackParams = attackInfo.get("attackParams", {})
        if isinstance(attackParams, dict) and attackParams:
            for paramKey, paramValue in attackParams.items():
                st.markdown(f"- {formatAttackParamLabel(str(paramKey))}: `{paramValue}`")
        else:
            st.caption("No parameters configured")


# Streamlit runs this file as "__main__" when the page is opened; gui.py imports it only for TIPS.
if __name__ == "__main__":
    render()
