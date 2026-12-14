# Projects page: create, open and delete projects, and view, clone and delete their previous runs.
import streamlit as st

from src.ui import common, state

TIPS = [
    "Each project keeps its own environment, attacks and results. Changes are saved automatically.",
    "Every completed run is saved under Previous Runs automatically.",
    "Choose a previous run to view it. Every page becomes read-only until you go back to the current project.",
    "Previous runs are read-only. Clone one to edit its configuration as a new project.",
    "Projects can't be switched, created or deleted while attacks are running.",
]


def render():
    st.title("Projects")
    hasProject = bool(state.getProject().projectName)
    # Headings and boxes sit in separate rows so both boxes start at the same height.
    projectHeading, runsHeading = st.columns(2, gap="large", vertical_alignment="center")
    with projectHeading:
        renderProjectHeading()
    if hasProject:
        runsHeading.subheader("Previous Runs")
    projectColumn, runsColumn = st.columns(2, gap="large")
    with projectColumn:
        renderProjectList()
    if hasProject:
        with runsColumn:
            displayPreviousRuns()


def renderProjectHeading():
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Your Projects")
        st.space("stretch")
        if st.button("Create Project", key="open_add_project", disabled=state.isRunning()):
            addProjectDialog()


def renderProjectList():
    project = state.getProject()
    running = state.isRunning()
    projectNames = project.getProjects()

    if not projectNames:
        st.info("Add a project to start configuring attacks.")
        return

    with st.container(border=True):
        for projectName in projectNames:
            isCurrent = projectName == project.projectName
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{projectName}**" + (" · :green[Current]" if isCurrent else ""))
                st.space("stretch")
                if isCurrent:
                    if st.button(
                        ":red[Delete Project]",
                        key="delete_project",
                        disabled=len(projectNames) <= 1 or running,
                        help="At least one project must remain." if len(projectNames) <= 1 else None,
                    ):
                        confirmDeleteProject(projectName)
                else:
                    st.button(
                        "Open",
                        key=f"open_project_{projectName}",
                        disabled=running,
                        on_click=openProject,
                        args=(projectName,),
                    )
    st.caption("Changes are saved automatically.")


def openProject(projectName):
    # Same as choosing it in the old project dropdown: select it and show its latest run.
    state.getProject().selectProject(projectName)
    state.stopViewingSnapshot()
    st.session_state.resultsProjectName = projectName


@st.dialog("Create project")
def addProjectDialog():
    with st.form("add_project_form", clear_on_submit=True, border=False):
        projectName = st.text_input("Project name")
        submitted = st.form_submit_button("Create Project")

    if submitted:
        try:
            state.getProject().addProject(projectName)
            state.getProject().selectProject(projectName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.reset_snapshot_selection = True
            st.rerun()


@st.dialog("Delete project?")
def confirmDeleteProject(projectName):
    st.warning(f"Delete project **{projectName}**? Its previous runs will no longer be listed. This cannot be undone.")
    confirm, cancel = st.columns(2)
    if confirm.button(":red[Delete project]", key="confirm_delete_project"):
        try:
            state.getProject().deleteProject(projectName)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            st.session_state.reset_snapshot_selection = True
            st.rerun()
    if cancel.button("Cancel", key="cancel_delete_project"):
        st.rerun()


def displayPreviousRuns():
    # Every completed run is saved automatically. Choosing one shows it read-only on every page.
    project = state.getProject()
    runsById = {
        entry["runId"]: entry
        for entry in project.listArchivedRuns()
        # Runs saved before runs recorded their project have no projectName; they stay visible everywhere.
        if entry.get("projectName") in (None, project.projectName)
    }
    if st.session_state.pop("reset_snapshot_selection", False):
        st.session_state.snapshot_selection = ""
    elif "snapshot_selection" not in st.session_state:
        # Streamlit forgets a widget's value while its page isn't shown; restore it from the run in view.
        st.session_state.snapshot_selection = (state.getViewingSnapshot() or {}).get("runId", "")
    if st.session_state.get("snapshot_selection", "") not in [""] + list(runsById):
        st.session_state.snapshot_selection = ""

    with st.container(border=True):
        selected = st.selectbox(
            "View run",
            options=[""] + list(runsById),
            format_func=lambda value: (
                f"{runsById[value]['archiveName']} ({runsById[value]['createdAt']})" if value else "Current project"
            ),
            key="snapshot_selection",
            disabled=state.isRunning(),
        )
        current = state.getViewingSnapshot() or {}
        if selected and current.get("runId") != selected:
            run = project.loadRun(selected)
            if not run or not run.get("archived") or not isinstance(run.get("config"), dict):
                st.error("This run could not be loaded.")
            else:
                state.loadRunSnapshotIntoSession(run)
                st.session_state.viewingSnapshot = {
                    "runId": selected,
                    "name": run["archiveName"],
                    "config": run["config"],
                }
        elif not selected and current:
            state.loadRunSnapshotIntoSession()

        if selected and (state.getViewingSnapshot() or {}).get("runId") == selected:
            st.caption("Previous runs are read-only. Clone one to edit its configuration as a new project.")
            view, clone, delete = st.columns(3)
            if view.button("View Results", key=f"view_results_{selected}", width="stretch", icon=":material/bar_chart:"):
                common.switchPage("Results")
            if clone.button("Clone Run", key=f"clone_snapshot_{selected}", width="stretch"):
                cloneRunDialog(selected)
            if delete.button(":red[Delete Run]", key=f"delete_snapshot_{selected}", width="stretch"):
                deleteRunDialog(selected, runsById[selected]["archiveName"])
        if not runsById:
            st.caption("No runs yet. Every completed run is saved here automatically.")


@st.dialog("Clone run")
def cloneRunDialog(runId):
    with st.form("clone_snapshot_form", clear_on_submit=True, border=False):
        draftName = st.text_input("New project name", key="clone_draft_name")
        submitted = st.form_submit_button("Clone Run")
    if submitted:
        try:
            state.getProject().cloneSnapshot(runId, draftName)
        except (OSError, ValueError, TypeError) as error:
            st.error(str(error))
        else:
            st.session_state.reset_snapshot_selection = True
            st.session_state.pop("viewingSnapshot", None)
            st.rerun()
    if st.button("Cancel", key="cancel_clone_snapshot"):
        st.rerun()


@st.dialog("Delete run?")
def deleteRunDialog(runId, runName):
    st.warning(f"Delete run **{runName}**? This cannot be undone.")
    confirm, cancel = st.columns(2)
    if confirm.button(":red[Delete Run]", key="confirm_delete_snapshot"):
        try:
            state.getProject().deleteArchivedRun(runId)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            state.loadRunSnapshotIntoSession()
            st.session_state.reset_snapshot_selection = True
            st.rerun()
    if cancel.button("Cancel", key="cancel_delete_snapshot"):
        st.rerun()


# Streamlit runs this file as "__main__" when the page is opened; gui.py imports it only for TIPS.
if __name__ == "__main__":
    render()
