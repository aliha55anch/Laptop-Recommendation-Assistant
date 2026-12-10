"""Member 3: group similar laptops with K-Means clustering."""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from data_module import load_clean_data
from price_module import RANDOM_SEED

MODEL_FILE = os.path.join("models", "cluster_model.joblib")
RESULTS_FILE = os.path.join("models", "cluster_results.csv")
CHART_DIR = "charts"

# Values of k to compare. k = 2 is left out because it nearly always scores
# highest and only splits "weak" from "strong", which is not useful.
K_VALUES = list(range(3, 9))

# Inputs of the model. Price is not here: it is only used to describe the groups.
FEATURES = [
    "RAM_GB",
    "Storage_GB",
    "CPU_Tier",
    "CPU_Generation",
    "GPU_Type_Code",
    "GPU_VRAM_GB",
    "Screen_Inches",
]


def load_model_data():
    """Load all laptops from the clean data."""
    return load_clean_data()


def prepare_data():
    """Scale the features so RAM (4-36) and storage (64-1024) count equally."""
    df = load_model_data()
    scaler = StandardScaler().fit(df[FEATURES])
    return df, scaler, scaler.transform(df[FEATURES])


def compare_k(scaled):
    """Score every k. Inertia: tightness of groups. Silhouette: how separate they are."""
    rows = []
    for k in K_VALUES:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED).fit(scaled)
        rows.append({
            "k": k,
            "Inertia": round(km.inertia_, 1),
            "Silhouette": round(silhouette_score(scaled, km.labels_), 3),
        })
    return pd.DataFrame(rows)


def choose_k(table):
    """The k with the highest silhouette score."""
    return int(table.loc[table["Silhouette"].idxmax(), "k"])


def train_kmeans(scaled, k):
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED).fit(scaled)


def rank_groups(df, labels):
    """Number the groups 1..k from the lowest average price to the highest."""
    average = df.assign(_raw=labels).groupby("_raw")["Price_PKR"].mean().sort_values()
    return {raw: rank for rank, raw in enumerate(average.index, start=1)}


def group_names(k):
    return {number: f"Group {number}" for number in range(1, k + 1)}


def build_profile(df, groups):
    """Average specs, average price and size of each group."""
    data = df.assign(Group=groups)
    profile = data.groupby("Group")[FEATURES + ["Price_PKR"]].mean()
    profile["Dedicated_GPU_Share"] = data.groupby("Group")["GPU_Type_Code"].mean()
    profile["Laptops"] = data["Group"].value_counts()
    return profile.drop(columns="GPU_Type_Code").round(2)


def describe_group(row):
    """One plain sentence about a group, made from its profile row."""
    graphics = ("mostly dedicated graphics" if row["Dedicated_GPU_Share"] >= 0.5
                else "mostly integrated graphics")
    return (f"about {row['RAM_GB']:.0f} GB RAM, {row['Storage_GB']:.0f} GB storage, "
            f"processor tier {row['CPU_Tier']:.1f}, {graphics}, "
            f"average price PKR {row['Price_PKR']:,.0f}")


def assign_groups(df, saved):
    """Group number of every laptop in df, using the saved scaler and model."""
    scaled = saved["scaler"].transform(df[FEATURES])
    raw = saved["model"].predict(scaled)
    return pd.Series(raw, index=df.index).map(saved["rank"])


def make_row(specs):
    """Turn the user's choices into one row with the model's inputs.
    specs is a dict, for example:
    {"RAM_GB": 16, "Storage_GB": 512, "CPU_Tier": 4, "CPU_Generation": 12,
     "GPU_Type": "Integrated", "GPU_VRAM_GB": 0, "Screen_Inches": 15.6}"""
    dedicated = specs["GPU_Type"] == "Dedicated"
    row = {
        "RAM_GB": specs["RAM_GB"],
        "Storage_GB": specs["Storage_GB"],
        "CPU_Tier": specs["CPU_Tier"],
        "CPU_Generation": specs["CPU_Generation"],
        "GPU_Type_Code": 1 if dedicated else 0,
        "GPU_VRAM_GB": specs["GPU_VRAM_GB"] if dedicated else 0,
        "Screen_Inches": specs["Screen_Inches"],
    }
    return pd.DataFrame([row])[FEATURES]


def predict_group(specs, saved):
    """The group number (1..k) a laptop with these specs belongs to."""
    scaled = saved["scaler"].transform(make_row(specs))
    return int(saved["rank"][saved["model"].predict(scaled)[0]])


def similar_laptops(specs, saved, df, count=5):
    """The laptops in the same group as these specs, closest first."""
    group = predict_group(specs, saved)
    members = df[assign_groups(df, saved) == group]
    wanted = saved["scaler"].transform(make_row(specs))
    distance = np.linalg.norm(saved["scaler"].transform(members[FEATURES]) - wanted,
                              axis=1)
    return group, members.assign(Distance=distance).sort_values("Distance").head(count)


def make_charts(table, k, scaled, groups, out_dir=CHART_DIR):
    os.makedirs(out_dir, exist_ok=True)

    # Chart 10: elbow (inertia) and silhouette for every k
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(table["k"], table["Inertia"], marker="o")
    left.set_title("Elbow: inertia for each k")
    left.set_xlabel("Number of groups (k)")
    left.set_ylabel("Inertia (lower = tighter groups)")
    right.plot(table["k"], table["Silhouette"], marker="o", color="tab:green")
    right.axvline(k, linestyle="--", color="grey", label=f"chosen k = {k}")
    right.set_title("Silhouette for each k")
    right.set_xlabel("Number of groups (k)")
    right.set_ylabel("Silhouette (higher = more separate)")
    right.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "10_cluster_elbow.png"), dpi=120)
    plt.close(fig)

    # Chart 11: all laptops on a flat 2D map (PCA squeezes 7 features into 2)
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    points = pca.fit_transform(scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    for number in sorted(groups.unique()):
        mask = (groups == number).to_numpy()
        ax.scatter(points[mask, 0], points[mask, 1], s=18, alpha=0.7,
                   label=f"Group {number}")
    ax.set_title("Laptop groups (2D map of the specifications)")
    ax.set_xlabel(f"Component 1 ({pca.explained_variance_ratio_[0]:.0%} of variation)")
    ax.set_ylabel(f"Component 2 ({pca.explained_variance_ratio_[1]:.0%} of variation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "11_cluster_groups.png"), dpi=120)
    plt.close(fig)


def save_model(saved, path=MODEL_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(saved, path)


def load_model(path=MODEL_FILE):
    return joblib.load(path)


def build_saved(df, scaler, scaled, k):
    """Train the final model and pack everything the web page needs."""
    km = train_kmeans(scaled, k)
    rank = rank_groups(df, km.labels_)
    groups = pd.Series(km.labels_, index=df.index).map(rank)
    profile = build_profile(df, groups)
    saved = {"model": km, "scaler": scaler, "features": FEATURES, "k": k,
             "rank": rank, "names": group_names(k), "profile": profile,
             "silhouette": silhouette_score(scaled, km.labels_)}
    return saved, groups


if __name__ == "__main__":
    df, scaler, scaled = prepare_data()
    print(f"Laptops: {len(df)}   Features: {', '.join(FEATURES)}")

    print("\nComparing the number of groups:")
    table = compare_k(scaled)
    print(table.to_string(index=False))

    k = choose_k(table)
    saved, groups = build_saved(df, scaler, scaled, k)
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    table.to_csv(RESULTS_FILE, index=False)
    make_charts(table, k, scaled, groups)
    save_model(saved)

    print(f"\nChosen k = {k} (silhouette {saved['silhouette']:.3f})")
    print("\nGroup profiles (group 1 = lowest average price):")
    print(saved["profile"].to_string())
    for number, row in saved["profile"].iterrows():
        print(f"  Group {number}: {describe_group(row)}")
    print(f"\nSaved charts 10 and 11 in {CHART_DIR}/")
    print(f"Saved the model to {MODEL_FILE}")
    print(f"Saved the comparison table to {RESULTS_FILE}")
