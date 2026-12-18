"""Streamlit application for the H2 City Hotel project.

Run from the repository root:
    streamlit run app.py

Each task has its own page module in src/app/ with a render() function.
"""

import streamlit as st

from src.app import classification_page, clustering_page, regression_page


st.set_page_config(page_title="City Hotel ML project", layout="wide")

PAGES = {
    "Regression (ADR)": regression_page.render,
    "Classification (IsCanceled)": classification_page.render,
    "Clustering": clustering_page.render,
}

choice = st.sidebar.radio("Task", list(PAGES))
st.sidebar.divider()
PAGES[choice]()
