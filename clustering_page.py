"""Member 3: the "Laptop Groups" web page."""
import os

import pandas as pd
import streamlit as st

from clustering_module import (CHART_DIR, MODEL_FILE, RESULTS_FILE, describe_group,
                               load_model, similar_laptops)
from data_module import load_clean_data


def page_laptop_groups():
    st.header("Laptop Groups")
    st.write("K-Means clustering sorts the laptops into groups of similar "
             "specifications. It does not use the price to make the groups. "
             "Describe a laptop to see its group and the most similar laptops.")

    if not os.path.exists(MODEL_FILE):
        st.info("The model is not trained yet. Run 'python clustering_module.py' first.")
        return
    saved = load_model()
    df = load_clean_data()

    st.subheader("The groups")
    st.write(f"{saved['k']} groups were found. Group 1 has the lowest average price "
             f"and group {saved['k']} the highest.")
    for number, row in saved["profile"].iterrows():
        st.write(f"**Group {number}** ({int(row['Laptops'])} laptops): "
                 f"{describe_group(row)}")

    st.subheader("Find similar laptops")
    series_tier = df.groupby("CPU_Series")["CPU_Tier"].median().sort_values().astype(int)
    series_list = list(series_tier.index)

    col1, col2 = st.columns(2)
    with col1:
        series = st.selectbox("Processor", series_list,
                              index=series_list.index("Core i5")
                              if "Core i5" in series_list else 0, key="grp_series")
        generation = st.number_input("Processor generation", min_value=1, max_value=14,
                                     value=12, step=1, key="grp_generation")
        gpu_type = st.radio("Graphics", ["Integrated", "Dedicated"], horizontal=True,
                            key="grp_gpu")
        vram = 0
        if gpu_type == "Dedicated":
            vram = st.selectbox("Graphics memory (GB)", [2, 4, 6, 8, 12, 16], index=2,
                                key="grp_vram")
    with col2:
        ram = st.selectbox("RAM (GB)", [4, 8, 16, 32, 64], index=2, key="grp_ram")
        storage = st.selectbox("Storage (GB)", [128, 256, 512, 1024, 2048], index=2,
                               key="grp_storage")
        screen = st.selectbox("Screen size (inches)",
                              [11.6, 13.3, 14.0, 15.6, 16.0, 17.3], index=3,
                              key="grp_screen")

    if st.button("Find group", type="primary"):
        specs = {"RAM_GB": ram, "Storage_GB": storage,
                 "CPU_Tier": int(series_tier[series]), "CPU_Generation": generation,
                 "GPU_Type": gpu_type, "GPU_VRAM_GB": vram, "Screen_Inches": screen}
        group, similar = similar_laptops(specs, saved, df)
        st.success(f"This laptop belongs to Group {group}: "
                   f"{describe_group(saved['profile'].loc[group])}")
        st.write("Most similar laptops in this group:")
        shown = similar[["Listing_Title", "Condition", "RAM_GB", "Storage_GB",
                         "Price_PKR"]].rename(columns={"Listing_Title": "Laptop",
                                                       "Price_PKR": "Price (PKR)"})
        st.dataframe(shown, hide_index=True)

    st.subheader("How the groups were made")
    st.metric("Silhouette score", f"{saved['silhouette']:.2f}",
              help="From -1 to 1. Higher means the groups are more separate.")

    if os.path.exists(RESULTS_FILE):
        st.write("Number of groups compared (the highest silhouette was chosen):")
        st.dataframe(pd.read_csv(RESULTS_FILE), hide_index=True)

    for file, title in [("10_cluster_elbow.png", "Elbow and silhouette for each k"),
                        ("11_cluster_groups.png", "The groups on a 2D map")]:
        path = os.path.join(CHART_DIR, file)
        if os.path.exists(path):
            st.write(title)
            st.image(path)


# Lets you open this page on its own: streamlit run clustering_page.py
if __name__ == "__main__":
    page_laptop_groups()
