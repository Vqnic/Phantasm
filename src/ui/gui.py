# Phantasm's Streamlit entry point: shared setup, navigation, the sidebar and the bottom bar.

import streamlit as st

from src.ui import common, runBar, sidebar, state
from src.ui.views import attacks, environment, projects, results

# Page title -> its module. Each page is registered by file path (relative to this file) so tests can open it
# with AppTest.switch_page("views/<name>.py").
PAGES = {"Projects": projects, "Environment": environment, "Attacks": attacks, "Results": results}

st.set_page_config(page_title="Phantasm", layout="wide")
state.initialise()

pages = [
    st.Page(f"views/{title.lower()}.py", title=title, url_path=title.lower(), default=title == "Projects")
    for title in PAGES
]
common.setPages(pages)
currentPage = st.navigation(pages, position="top")

sidebar.render(PAGES[currentPage.title].TIPS)
currentPage.run()

# Drawn after the page so it reflects anything the page just changed; st.bottom pins it in place regardless.
with st.bottom:
    runBar.render()
