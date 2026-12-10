"""Main application: one menu for all the pages."""
import os
import subprocess
import sys

import streamlit as st

from clustering_module import MODEL_FILE as CLUSTER_MODEL_FILE
from clustering_page import page_laptop_groups
from finder_pages import page_data_charts, page_find_laptop, page_price_check
from prediction_module import MODEL_FILE as LEVEL_MODEL_FILE
from prediction_page import page_price_level
from price_module import MODEL_FILE as PRICE_MODEL_FILE

# The modules use paths like "data/...", so always work from the project folder
os.chdir(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Smart Laptop Recommendation Assistant", layout="wide")

# Saved models are not stored on GitHub, so train any that are missing
for model_file, script in [(PRICE_MODEL_FILE, "price_module.py"),
                           (LEVEL_MODEL_FILE, "prediction_module.py"),
                           (CLUSTER_MODEL_FILE, "clustering_module.py")]:
    if not os.path.exists(model_file):
        with st.spinner(f"First run: training the model from {script}..."):
            subprocess.run([sys.executable, script], check=True)

PAGES = {
    "Find Laptop": page_find_laptop,
    "Data Charts": page_data_charts,
    "Price Check": page_price_check,
    "Price Level": page_price_level,
    "Laptop Groups": page_laptop_groups,
}

st.sidebar.title("Laptop Assistant")
page = st.sidebar.radio("Page", list(PAGES))
PAGES[page]()
