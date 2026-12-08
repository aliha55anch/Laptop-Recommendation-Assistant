"""Member 2: the "Price Level" web page."""
import os

import pandas as pd
import streamlit as st

from data_module import load_clean_data
from prediction_module import (CHART_DIR, MODEL_FILE, RESULTS_FILE, explain_rules,
                               load_model, predict_level)


def page_price_level():
    st.header("Price Level")
    st.write("Enter a laptop's specifications. A Decision Tree predicts whether it "
             "is Basic, Mid-Range or Premium. No price is needed.")

    if not os.path.exists(MODEL_FILE):
        st.info("The model is not trained yet. Run 'python prediction_module.py' first.")
        return
    saved = load_model()
    df = load_clean_data()

    # Each processor name and its usual tier, taken from the data
    series_tier = df.groupby("CPU_Series")["CPU_Tier"].median().sort_values().astype(int)
    series_list = list(series_tier.index)

    col1, col2 = st.columns(2)
    with col1:
        condition = st.radio("Condition", ["Used", "New"], horizontal=True)
        series = st.selectbox("Processor", series_list,
                              index=series_list.index("Core i5")
                              if "Core i5" in series_list else 0)
        generation = st.number_input("Processor generation", min_value=1, max_value=14,
                                     value=12, step=1,
                                     help="Intel: 12 for 12th Gen. Apple M2: 2.")
        gpu_type = st.radio("Graphics", ["Integrated", "Dedicated"], horizontal=True)
        vram = 0
        if gpu_type == "Dedicated":
            vram = st.selectbox("Graphics memory (GB)", [2, 4, 6, 8, 12, 16], index=2)
    with col2:
        ram = st.selectbox("RAM (GB)", [4, 8, 16, 32, 64], index=2)
        storage = st.selectbox("Storage (GB)", [128, 256, 512, 1024, 2048], index=2)
        storage_type = st.radio("Storage type", ["SSD", "HDD"], horizontal=True)

    if st.button("Predict price level", type="primary"):
        specs = {"RAM_GB": ram, "Storage_GB": storage, "Storage_Type": storage_type,
                 "CPU_Tier": int(series_tier[series]), "CPU_Generation": generation,
                 "GPU_Type": gpu_type, "GPU_VRAM_GB": vram, "Condition": condition}
        level = predict_level(specs, saved)
        low, high = saved["limits"]
        ranges = {
            "Basic": f"up to PKR {low:,.0f}",
            "Mid-Range": f"above PKR {low:,.0f} up to PKR {high:,.0f}",
            "Premium": f"above PKR {high:,.0f}",
        }
        st.success(f"Predicted level: {level} ({ranges[level]})")

        st.subheader("Tree rules used")
        for number, rule in enumerate(explain_rules(specs, saved), start=1):
            st.write(f"{number}. {rule}")

    st.subheader("Decision Tree results")
    scores = saved["test_scores"]
    c1, c2 = st.columns(2)
    c1.metric("Accuracy on unseen laptops", f"{scores['Accuracy']:.1%}")
    c2.metric("F1 score", f"{scores['F1']:.2f}")

    if os.path.exists(RESULTS_FILE):
        st.write("Settings compared with 5-fold cross-validation:")
        st.dataframe(pd.read_csv(RESULTS_FILE, dtype={"Max depth": str}),
                     hide_index=True)

    for file, title in [("8_confusion_matrix.png", "Confusion matrix"),
                        ("9_decision_tree.png", "First 3 levels of the tree")]:
        path = os.path.join(CHART_DIR, file)
        if os.path.exists(path):
            st.write(title)
            st.image(path)


# Lets you open this page on its own: streamlit run prediction_page.py
if __name__ == "__main__":
    page_price_level()
