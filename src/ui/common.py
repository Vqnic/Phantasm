"""Pieces every page shares: links to other pages and the standard notices."""
import streamlit as st

from src.ui import state


def setPages(pages):
    # Called once per rerun by gui.py so any part of the UI can link to a page by its title.
    st.session_state.navigationPages = {page.title: page for page in pages}


def pageLink(title, label=None, icon=None):
    st.page_link(st.session_state.navigationPages[title], label=label or title, icon=icon)


def switchPage(title):
    st.switch_page(st.session_state.navigationPages[title])


def showNoProjectMessage():
    st.info("Create or open a project first.")
    pageLink("Projects", label="Go to Projects", icon=":material/folder_open:")


def showReadOnlyBanner():
    viewing = state.getViewingSnapshot()
    if viewing:
        st.info(f"Viewing previous run **{viewing['name']}** (read-only).")
