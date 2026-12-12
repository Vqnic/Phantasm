"""The sidebar: what Phantasm is, and tips for the page being shown."""
import streamlit as st


def render(tips):
    with st.sidebar:
        st.header("Phantasm")
        st.caption(
            "An adversarial AI lab for generating adversarial attacks and benchmarking models against them "
            "in a consistent environment."
        )
        st.divider()
        st.subheader("Tips")
        # All tips in one element: pages have different numbers of tips, and separate elements could leave
        # a previous page's extra tip behind, faded, after switching pages.
        st.markdown("\n".join(f"- {tip}" for tip in tips))
