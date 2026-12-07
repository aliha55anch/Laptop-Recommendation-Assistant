import os
import pandas as pd
import streamlit as st

from data_module import CHART_DIR, USE_REQUIREMENTS, filter_laptops, load_clean_data
from price_module import check_price, load_model

@st.cache_data
def get_data():
    return load_clean_data()


@st.cache_resource
def get_price_model():
    return load_model()


def row_to_specs(row):
    """Turn one laptop row from the dataset into the specs the price model needs."""
    return {
        "RAM_GB": row["RAM_GB"], "Storage_GB": row["Storage_GB"],
        "Storage_Type": row["Storage_Type"], "CPU_Tier": row["CPU_Tier"],
        "CPU_Generation": row["CPU_Generation"], "GPU_Type": row["GPU_Type"],
        "GPU_VRAM_GB": row["GPU_VRAM_GB"], "Screen_Inches": row["Screen_Inches"],
        "Condition": row["Condition"], "Brand": row["Brand"],
    }


def page_find_laptop():
    st.header("Find a Laptop")
    st.write("Enter your budget and needs to see matching laptops from the "
             "Pakistani market. Prices are in PKR.")
    df = get_data()

    col1, col2 = st.columns(2)
    with col1:
        budget = st.number_input("Budget (PKR)", min_value=10_000, max_value=1_500_000,
                                 value=150_000, step=5_000)
        use = st.selectbox("Intended use", list(USE_REQUIREMENTS.keys()))
        condition = st.radio("Condition", ["Any", "New", "Used"], horizontal=True)
    with col2:
        min_ram = st.selectbox("Minimum RAM (GB)", [0, 4, 8, 16, 32],
                               format_func=lambda v: "Any" if v == 0 else f"{v} GB")
        min_storage = st.selectbox("Minimum storage (GB)", [0, 256, 512, 1024],
                                   format_func=lambda v: "Any" if v == 0 else f"{v} GB")
        graphics = st.radio("Graphics card", ["Any", "Integrated", "Dedicated"],
                            horizontal=True)

    need = USE_REQUIREMENTS[use]
    st.caption(f"'{use}' needs at least {need['min_ram']} GB RAM and processor tier "
               f"{need['min_tier']}" + (" and a dedicated graphics card." if need["need_gpu"] else "."))

    if st.button("Find laptops", type="primary"):
        results = filter_laptops(df, budget=budget, use=use, min_ram=min_ram,
                                 min_storage=min_storage, graphics=graphics,
                                 condition=condition)
        if results.empty:
            st.warning("No laptops match these needs. Try a higher budget, "
                       "'Any' condition or fewer requirements.")
            return

        model = get_price_model()
        full_rows = df.set_index("Laptop_ID").loc[results["Laptop_ID"]].reset_index()
        fair_prices, labels = [], []
        for _, row in full_rows.iterrows():
            fair, label, _ = check_price(row_to_specs(row), row["Price_PKR"], model)
            fair_prices.append(fair)
            labels.append(label)
        results["Fair price (PKR)"] = fair_prices
        results["Deal"] = labels

        st.success(f"Found {len(results)} matching laptops (best specifications first).")
        show = results.rename(columns={
            "RAM_GB": "RAM (GB)", "Storage_GB": "Storage (GB)", "Storage_Type": "Type",
            "GPU_Name": "Graphics", "GPU_VRAM_GB": "GPU memory (GB)",
            "Screen_Inches": "Screen (inch)", "Price_PKR": "Price (PKR)"})
        show = show.drop(columns=["Laptop_ID"])
        for c in ["Price (PKR)", "Fair price (PKR)"]:
            show[c] = show[c].map(lambda v: f"{v:,.0f}")
        st.dataframe(show, hide_index=True)


CHARTS = [
    ("1_price_distribution.png", "Price distribution for new and used laptops"),
    ("2_brand_counts.png", "Number of laptops per brand"),
    ("3_ram_counts.png", "RAM sizes in the dataset"),
    ("4_average_price_by_ram_and_tier.png", "Average price by RAM and by processor tier"),
    ("5_new_vs_used_share.png", "Share of new and used listings"),
    ("6_predicted_vs_actual.png", "Random Forest: predicted vs actual price on test data"),
    ("7_feature_importance.png", "Specifications that affect price most"),
]


def page_data_charts():
    st.header("Data Charts")
    df = get_data()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Laptops", f"{len(df):,}")
    c2.metric("Brands", df["Brand"].nunique())
    c3.metric("Cheapest", f"PKR {df['Price_PKR'].min():,.0f}")
    c4.metric("Median price", f"PKR {df['Price_PKR'].median():,.0f}")
    st.caption("Source: nnlaptops.com (Hafeez Center, Lahore). All prices in PKR.")

    missing = 0
    for file, title in CHARTS:
        path = os.path.join(CHART_DIR, file)
        if os.path.exists(path):
            st.subheader(title)
            st.image(path)
        else:
            missing += 1
    if missing:
        st.info(f"{missing} chart(s) not found. Run 'python data_module.py' and "
                "'python price_module.py' to create them.")


def page_price_check():
    st.header("Price Check")
    st.write("Enter a laptop's specifications and its listed price. The Random "
             "Forest model estimates a fair market price and tells you whether "
             "the listing is a good deal.")
    df = get_data()
    model = get_price_model()

    series_tier = (df.groupby("CPU_Series")["CPU_Tier"].median()
                   .sort_values().astype(int))

    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", sorted(df["Brand"].unique()))
        condition = st.radio("Condition", ["Used", "New"], horizontal=True)
        series = st.selectbox("Processor", list(series_tier.index),
                              index=list(series_tier.index).index("Core i5")
                              if "Core i5" in series_tier.index else 0)
        generation = st.number_input("Processor generation", min_value=1, max_value=14,
                                     value=12, step=1,
                                     help="Intel: 12 for 12th Gen. AMD Ryzen 5500U: 5. Apple M2: 2.")
        screen = st.selectbox("Screen size (inch)", [13.3, 14.0, 15.6, 16.0, 17.3], index=2)
    with col2:
        ram = st.selectbox("RAM (GB)", [4, 8, 16, 32, 64], index=2)
        storage = st.selectbox("Storage (GB)", [128, 256, 512, 1024, 2048], index=2)
        storage_type = st.radio("Storage type", ["SSD", "HDD"], horizontal=True)
        gpu_type = st.radio("Graphics", ["Integrated", "Dedicated"], horizontal=True)
        vram = 0
        if gpu_type == "Dedicated":
            vram = st.selectbox("Graphics memory (GB)", [2, 4, 6, 8, 12, 16], index=2)

    listed = st.number_input("Listed price (PKR)", min_value=5_000, max_value=3_000_000,
                             value=150_000, step=1_000)

    if st.button("Check price", type="primary"):
        specs = {"RAM_GB": ram, "Storage_GB": storage, "Storage_Type": storage_type,
                 "CPU_Tier": int(series_tier[series]), "CPU_Generation": generation,
                 "GPU_Type": gpu_type, "GPU_VRAM_GB": vram, "Screen_Inches": screen,
                 "Condition": condition, "Brand": brand}
        fair, label, diff = check_price(specs, listed, model)

        m1, m2, m3 = st.columns(3)
        m1.metric("Listed price", f"PKR {listed:,.0f}")
        m2.metric("Estimated fair price", f"PKR {fair:,.0f}")
        m3.metric("Difference", f"{diff:+.1f}%")

        if label == "Good Deal":
            st.success(f"Good Deal: the listed price is {abs(diff):.1f}% below the estimate.")
        elif label == "Overpriced":
            st.error(f"Overpriced: the listed price is {diff:.1f}% above the estimate.")
        else:
            st.info("Fair: the listed price is within 10% of the estimate.")

        scores = model["test_scores"]
        st.caption(f"Model accuracy on unseen test data: R² = {scores['R2']:.2f}, "
                   f"average error = PKR {scores['MAE (PKR)']:,.0f}. "
                   "Treat the estimate as a guide, not an exact price.")