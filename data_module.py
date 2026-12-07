import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg") 
import matplotlib.pyplot as plt

DATA_FILE = os.path.join("data", "laptops-dataset.csv")
CLEAN_FILE = os.path.join("data", "clean_laptops.csv")
CHART_DIR = "charts"

MIN_PRICE = 8_000   
MAX_PRICE = 3_000_000  

def load_data(path=DATA_FILE):
    """Read the project dataset. The file itself is never changed."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns from {path}")
    return df

def clean_data(df):
    """Proposal Section 4, steps 4-7. Prints what each step removes or fills."""
    df = df.copy()
    report = [] 

    def log(step, before):
        report.append((step, before, len(df)))
        print(f"  {step:<55} {before:>5} -> {len(df):>5} rows")

    print("Cleaning:")

    n = len(df)
    df = df[df["Price_PKR"].notna()]
    log("Remove rows without a price", n)

    n = len(df)
    junk_words = ["charger", "battery", "bag", "adapter", "keyboard only",
                  "all models", "available in quantity"]
    title = df["Listing_Title"].str.lower()
    df = df[~title.apply(lambda t: any(w in t for w in junk_words))]
    log("Remove accessories and multi-model adverts", n)

    n = len(df)
    same_laptop = ["Brand", "Model", "CPU", "RAM_GB", "Storage_GB", "Storage_Type",
                   "GPU", "Screen_Inches", "Condition"]
    df = df.drop_duplicates(subset=same_laptop, keep="first")
    log("Remove duplicate listings", n)

    n = len(df)
    df = df[(df["Price_PKR"] >= MIN_PRICE) & (df["Price_PKR"] <= MAX_PRICE)]
    log(f"Remove prices outside PKR {MIN_PRICE:,}-{MAX_PRICE:,}", n)

    n = len(df)
    def not_extreme(prices):
        q1, q3 = prices.quantile(0.25), prices.quantile(0.75)
        iqr = q3 - q1
        return prices.between(q1 - 3 * iqr, q3 + 3 * iqr)
    df = df[df.groupby("Condition")["Price_PKR"].transform(not_extreme)]
    log("Remove extreme price outliers (3 x IQR, per condition)", n)

    print("Filling missing values:")
    df["Release_Year_Filled"] = df["Release_Year"].isna()
    df["Release_Year"] = df["Release_Year"].fillna(
        df.groupby("CPU_Generation")["Release_Year"].transform("median"))
    df["Release_Year"] = df["Release_Year"].fillna(df["Release_Year"].median()).round()
    df["Age_Years"] = df["Age_Years"].fillna(2026 - df["Release_Year"])
    print(f"  Release_Year / Age_Years filled: {df['Release_Year_Filled'].sum()} rows")

    was_missing = df["CPU_Generation"].isna()
    df["CPU_Generation"] = df["CPU_Generation"].fillna(
        df.groupby("CPU_Tier")["CPU_Generation"].transform("median"))
    df["CPU_Generation"] = df["CPU_Generation"].fillna(df["CPU_Generation"].median())
    df["CPU_Generation_Filled"] = df["CPU_Generation_Filled"] | was_missing
    print(f"  CPU_Generation filled:           {was_missing.sum()} rows")

    for col in ["RAM_GB", "Storage_GB"]:
        miss = df[col].isna()
        df[col] = df[col].fillna(df.groupby(["Condition", "CPU_Tier"])[col].transform("median"))
        df[f"{col}_Filled"] = miss
        print(f"  {col} filled:{'':>{24 - len(col)}}{miss.sum()} rows")

    df["PPI_Filled"] = df["PPI"].isna()
    df["PPI"] = df["PPI"].fillna(df.groupby("Screen_Inches")["PPI"].transform("median"))
    df["PPI"] = df["PPI"].fillna(df["PPI"].median())
    print(f"  PPI filled:                      {df['PPI_Filled'].sum()} rows")

    print(f"  Touchscreen set to 'Unknown':    {df['Touchscreen'].isna().sum()} rows")
    df["Touchscreen"] = df["Touchscreen"].fillna("Unknown")

    df["GPU"] = df["GPU"].fillna("Not listed")

    df["Use_For_Price_Model"] = df["Price_Repeated_Across_Variants"] == "No"

    df = df.reset_index(drop=True)
    df.insert(0, "Laptop_ID", range(1, len(df) + 1))
    return df, report


def encode_columns(df):
    """Proposal Section 4, step 7.
    Two-value columns become 0/1; Brand becomes one 0/1 column per brand
    (one-hot encoding), because brands have no natural order."""
    df = df.copy()
    df["Condition_Code"] = (df["Condition"] == "New").astype(int)       
    df["GPU_Type_Code"] = (df["GPU_Type"] == "Dedicated").astype(int)      
    df["Storage_Type_Code"] = (df["Storage_Type"] == "SSD").astype(int)   
    df["CPU_Power_Code"] = (df["CPU_Power"] == "High performance").astype(int)
    brand_cols = pd.get_dummies(df["Brand"], prefix="Brand", dtype=int)
    return pd.concat([df, brand_cols], axis=1)


def save_clean_data(df, path=CLEAN_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows and {df.shape[1]} columns to {path}")


def load_clean_data(path=CLEAN_FILE):
    """The prediction and clustering modules use this to read the clean dataset."""
    return pd.read_csv(path)


def make_charts(df, out_dir=CHART_DIR):
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    def save(name):
        path = os.path.join(out_dir, name)
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        saved.append(path)

    price_k = df["Price_PKR"] / 1000


    plt.figure(figsize=(8, 4.5))
    bins = np.linspace(0, price_k.max(), 31)
    for cond, color in [("Used", "#4C72B0"), ("New", "#DD8452")]:
        plt.hist(price_k[df["Condition"] == cond], bins=bins, alpha=0.65,
                 label=cond, color=color, edgecolor="white")
    plt.xlabel("Price (thousand PKR)")
    plt.ylabel("Number of laptops")
    plt.title("Price distribution: new vs used laptops")
    plt.legend()
    save("1_price_distribution.png")

    plt.figure(figsize=(8, 4.5))
    counts = df["Brand"].value_counts().sort_values()
    plt.barh(counts.index, counts.values, color="#4C72B0")
    for i, v in enumerate(counts.values):
        plt.text(v + 2, i, str(v), va="center", fontsize=9)
    plt.xlabel("Number of laptops")
    plt.title("Laptops per brand")
    save("2_brand_counts.png")

    # Chart 3: RAM counts
    plt.figure(figsize=(7, 4.5))
    ram = df["RAM_GB"].astype(int).value_counts().sort_index()
    plt.bar([f"{r} GB" for r in ram.index], ram.values, color="#55A868")
    for i, v in enumerate(ram.values):
        plt.text(i, v + 5, str(v), ha="center", fontsize=9)
    plt.xlabel("RAM")
    plt.ylabel("Number of laptops")
    plt.title("RAM sizes in the dataset")
    save("3_ram_counts.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    by_ram = df.groupby(df["RAM_GB"].astype(int))["Price_PKR"].mean() / 1000
    n_ram = df["RAM_GB"].astype(int).value_counts().sort_index()
    axes[0].bar([f"{r} GB" for r in by_ram.index], by_ram.values, color="#C44E52")
    for i, (avg, n) in enumerate(zip(by_ram.values, n_ram.values)):
        axes[0].text(i, avg + 10, f"n={n}", ha="center", fontsize=8)  
    axes[0].set_xlabel("RAM")
    axes[0].set_ylabel("Average price (thousand PKR)")
    axes[0].set_title("Average price by RAM")
    by_tier = df.groupby(df["CPU_Tier"].astype(int))["Price_PKR"].mean() / 1000
    axes[1].bar([str(t) for t in by_tier.index], by_tier.values, color="#8172B2")
    axes[1].set_xlabel("Processor tier (1 = Celeron ... 5 = i9 / Ryzen 9 / M Pro-Max)")
    axes[1].set_ylabel("Average price (thousand PKR)")
    axes[1].set_title("Average price by processor tier")
    save("4_average_price_by_ram_and_tier.png")

    plt.figure(figsize=(5.5, 5.5))
    share = df["Condition"].value_counts()
    plt.pie(share.values, labels=[f"{k}\n({v} laptops)" for k, v in share.items()],
            autopct="%1.0f%%", colors=["#4C72B0", "#DD8452"], startangle=90,
            wedgeprops={"edgecolor": "white"})
    plt.title("New vs used listings")
    save("5_new_vs_used_share.png")

    print(f"Saved {len(saved)} charts in {out_dir}/")
    return saved

USE_REQUIREMENTS = {
    "Study":                {"min_ram": 8,  "min_tier": 2, "need_gpu": False},
    "Office":               {"min_ram": 8,  "min_tier": 2, "need_gpu": False},
    "Programming":          {"min_ram": 16, "min_tier": 3, "need_gpu": False},
    "Gaming / Design":      {"min_ram": 16, "min_tier": 3, "need_gpu": True},
}

RESULT_COLUMNS = ["Laptop_ID", "Brand", "Model", "Condition", "CPU", "RAM_GB",
                  "Storage_GB", "Storage_Type", "GPU_Name", "GPU_VRAM_GB",
                  "Screen_Inches", "Resolution", "Price_PKR"]


def filter_laptops(df, budget, use="Study", min_ram=0, min_storage=0,
                   graphics="Any", condition="Any", top_n=20):
    """Return laptops that match the user's budget and needs.

    budget     : maximum price in PKR
    use        : "Study", "Office", "Programming" or "Gaming / Design"
    min_ram    : minimum RAM in GB chosen by the user
    min_storage: minimum storage in GB chosen by the user
    graphics   : "Any", "Integrated" or "Dedicated"
    condition  : "Any", "New" or "Used"
    Results are sorted by processor tier and RAM (strongest first), then price
    (cheapest first), so the best laptop for the money is at the top."""
    need = USE_REQUIREMENTS.get(use, USE_REQUIREMENTS["Study"])
    ram_needed = max(min_ram, need["min_ram"])

    mask = (df["Price_PKR"] <= budget) & (df["RAM_GB"] >= ram_needed)
    mask &= df["Storage_GB"] >= min_storage
    mask &= df["CPU_Tier"] >= need["min_tier"]
    if need["need_gpu"] or graphics == "Dedicated":
        mask &= df["GPU_Type"] == "Dedicated"
    elif graphics == "Integrated":
        mask &= df["GPU_Type"] == "Integrated"
    if condition in ("New", "Used"):
        mask &= df["Condition"] == condition

    result = df[mask].sort_values(["CPU_Tier", "RAM_GB", "Price_PKR"],
                                  ascending=[False, False, True])
    return result[RESULT_COLUMNS].head(top_n).reset_index(drop=True)

def run_data_pipeline():
    df = load_data()
    clean, report = clean_data(df)
    clean = encode_columns(clean)
    save_clean_data(clean)
    make_charts(clean)
    print("\nSummary for the report:")
    print(f"  Rows: {len(df)} -> {len(clean)}  ({len(df) - len(clean)} removed)")
    print(f"  Price range: PKR {clean['Price_PKR'].min():,} - {clean['Price_PKR'].max():,}")
    print(f"  New: {(clean['Condition'] == 'New').sum()}   Used: {(clean['Condition'] == 'Used').sum()}")
    print(f"  Rows used for the price model: {clean['Use_For_Price_Model'].sum()}")
    return clean


if __name__ == "__main__":
    clean = run_data_pipeline()

    print("\nFilter test: budget PKR 200,000, Programming, used or new")
    print(filter_laptops(clean, budget=200_000, use="Programming").head(5).to_string())