"""Streamlit application for the H2 City Hotel project.

Run from the repository root:
    streamlit run app.py

Each task has its own page module in src/app/ with a render() function.
The regression and classification pages are implemented; the clustering
page is a placeholder until that task is added.
"""

import streamlit as st

from src.app import classification_page, regression_page


st.set_page_config(page_title="City Hotel ML project", layout="wide")

PAGES = {
    "Regression (ADR)": regression_page.render,
}


def placeholder(task):
    def render():
        st.title(task)
        st.info(f"The {task.lower()} page has not been added yet.")
    return render


PAGES["Classification (IsCanceled)"] = classification_page.render
PAGES["Clustering"] = placeholder("Clustering")

choice = st.sidebar.radio("Task", list(PAGES))
st.sidebar.divider()
PAGES[choice]()
