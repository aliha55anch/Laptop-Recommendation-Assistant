import os
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

CLEAN_FILE = os.path.join("data", "clean_laptops.csv")
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "price_model.joblib")
RESULTS_FILE = os.path.join(MODEL_DIR, "price_model_results.csv")
CHART_DIR = "charts"

RANDOM_SEED = 42   
TEST_SIZE = 0.20  

NUMBER_FEATURES = [
    "RAM_GB",           
    "Storage_GB",       
    "Storage_Type_Code",  
    "CPU_Tier",            
    "CPU_Generation",      
    "GPU_Type_Code",      
    "GPU_VRAM_GB",       
    "Screen_Inches",      
    "Condition_Code",   
]

N_TREES = [100, 200, 300]
MAX_DEPTHS = [10, 20, None]   


def get_feature_columns(df):
    brand_cols = sorted(c for c in df.columns if c.startswith("Brand_"))
    return NUMBER_FEATURES + brand_cols


def prepare_data(path=CLEAN_FILE):
    df = pd.read_csv(path)
    df = df[df["Use_For_Price_Model"]].reset_index(drop=True)
    features = get_feature_columns(df)
    X = df[features]
    y = np.log(df["Price_PKR"])  
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    print(f"Rows for the price model: {len(df)}  "
          f"(training {len(X_train)}, testing {len(X_test)})")
    print(f"Inputs: {len(features)} columns")
    return X_train, X_test, y_train, y_test, features


def compare_settings(X_train, y_train):
    """Try every combination of trees and depth. Each setting is scored with
    5-fold cross-validation on the training data, so the test data stays unseen
    until the final evaluation."""
    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rows = []

    lr_scores = cross_val_score(LinearRegression(), X_train, y_train,
                                cv=folds, scoring="r2")
    rows.append({"Model": "Linear Regression (baseline)", "Trees": "-",
                 "Max depth": "-", "CV R2 (mean)": lr_scores.mean()})

    for trees in N_TREES:
        for depth in MAX_DEPTHS:
            rf = RandomForestRegressor(n_estimators=trees, max_depth=depth,
                                       random_state=RANDOM_SEED, n_jobs=-1)
            scores = cross_val_score(rf, X_train, y_train, cv=folds, scoring="r2")
            rows.append({"Model": "Random Forest", "Trees": trees,
                         "Max depth": "No limit" if depth is None else depth,
                         "CV R2 (mean)": scores.mean()})
            print(f"  Random Forest  trees={trees:<3}  depth={str(depth):<5}"
                  f"  CV R2 = {scores.mean():.3f}")

    table = pd.DataFrame(rows)
    table["CV R2 (mean)"] = table["CV R2 (mean)"].round(3)
    print(f"  Linear Regression baseline        CV R2 = {lr_scores.mean():.3f}")
    return table


def pick_best_setting(table):
    rf_rows = table[table["Model"] == "Random Forest"]
    best = rf_rows.loc[rf_rows["CV R2 (mean)"].idxmax()]
    depth = None if best["Max depth"] == "No limit" else int(best["Max depth"])
    print(f"Best setting: {best['Trees']} trees, max depth {best['Max depth']}")
    return int(best["Trees"]), depth


def evaluate(model, X_test, y_test):
    """Metrics in real PKR (the model predicts log price, so convert back)."""
    actual = np.exp(y_test)
    predicted = np.exp(model.predict(X_test))
    return {
        "MAE (PKR)": mean_absolute_error(actual, predicted),
        "RMSE (PKR)": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }, actual, predicted


def train_final_models(X_train, X_test, y_train, y_test, trees, depth):
    rf = RandomForestRegressor(n_estimators=trees, max_depth=depth,
                               random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    lr = LinearRegression().fit(X_train, y_train)

    rf_scores, actual, predicted = evaluate(rf, X_test, y_test)
    lr_scores, _, _ = evaluate(lr, X_test, y_test)

    print("\nTest results (20% unseen data):")
    print(f"  {'Model':<30}{'MAE (PKR)':>12}{'RMSE (PKR)':>13}{'R2':>8}")
    for name, s in [("Random Forest", rf_scores), ("Linear Regression (baseline)", lr_scores)]:
        print(f"  {name:<30}{s['MAE (PKR)']:>12,.0f}{s['RMSE (PKR)']:>13,.0f}{s['R2']:>8.3f}")
    return rf, rf_scores, lr_scores, actual, predicted


def make_model_charts(rf, features, actual, predicted, out_dir=CHART_DIR):
    os.makedirs(out_dir, exist_ok=True)

    # Chart 6: predicted vs actual prices
    plt.figure(figsize=(6.5, 6))
    plt.scatter(actual / 1000, predicted / 1000, alpha=0.6, color="#4C72B0", edgecolor="white")
    top = max(actual.max(), predicted.max()) / 1000
    plt.plot([0, top], [0, top], "r--", label="Perfect prediction")
    plt.xlabel("Actual price (thousand PKR)")
    plt.ylabel("Predicted price (thousand PKR)")
    plt.title("Random Forest: predicted vs actual price (test data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "6_predicted_vs_actual.png"), dpi=120)
    plt.close()

    imp = pd.Series(rf.feature_importances_, index=features).sort_values().tail(12)
    plt.figure(figsize=(8, 5))
    plt.barh(imp.index, imp.values, color="#55A868")
    plt.xlabel("Importance")
    plt.title("What affects laptop price most (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "7_feature_importance.png"), dpi=120)
    plt.close()
    print("Saved charts 6 and 7 in charts/")


def save_model(rf, features, rf_scores, path=MODEL_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"model": rf, "features": features, "test_scores": rf_scores}, path)
    print(f"Saved model to {path}")


def load_model(path=MODEL_FILE):
    return joblib.load(path)

def estimate_price(specs, saved=None):
    """specs is a dict, for example:
    {"RAM_GB": 16, "Storage_GB": 512, "Storage_Type": "SSD", "CPU_Tier": 4,
     "CPU_Generation": 12, "GPU_Type": "Integrated", "GPU_VRAM_GB": 0,
     "Screen_Inches": 15.6, "Condition": "Used", "Brand": "Dell"}
    Returns the estimated fair price in PKR."""
    saved = saved or load_model()
    row = {f: 0 for f in saved["features"]}
    row.update({
        "RAM_GB": specs["RAM_GB"],
        "Storage_GB": specs["Storage_GB"],
        "Storage_Type_Code": 1 if specs["Storage_Type"] == "SSD" else 0,
        "CPU_Tier": specs["CPU_Tier"],
        "CPU_Generation": specs["CPU_Generation"],
        "GPU_Type_Code": 1 if specs["GPU_Type"] == "Dedicated" else 0,
        "GPU_VRAM_GB": specs["GPU_VRAM_GB"] if specs["GPU_Type"] == "Dedicated" else 0,
        "Screen_Inches": specs["Screen_Inches"],
        "Condition_Code": 1 if specs["Condition"] == "New" else 0,
    })
    brand_col = "Brand_" + specs["Brand"]
    if brand_col in row:
        row[brand_col] = 1
    X = pd.DataFrame([row])[saved["features"]]
    return float(np.exp(saved["model"].predict(X)[0]))


def deal_label(listed_price, fair_price):
    """Proposal: Good Deal if at least 10% below the estimate,
    Overpriced if at least 10% above, otherwise Fair."""
    difference = (listed_price - fair_price) / fair_price
    if difference <= -0.10:
        return "Good Deal"
    if difference >= 0.10:
        return "Overpriced"
    return "Fair"


def check_price(specs, listed_price, saved=None):
    """Returns (fair price, label, difference %) for the Price Check page."""
    fair = estimate_price(specs, saved)
    diff = (listed_price - fair) / fair * 100
    return round(fair, -2), deal_label(listed_price, fair), round(diff, 1)

def run_price_model():
    X_train, X_test, y_train, y_test, features = prepare_data()

    print("\nComparing settings (5-fold cross-validation on training data):")
    table = compare_settings(X_train, y_train)
    trees, depth = pick_best_setting(table)

    rf, rf_scores, lr_scores, actual, predicted = train_final_models(
        X_train, X_test, y_train, y_test, trees, depth)

    os.makedirs(MODEL_DIR, exist_ok=True)
    table["Chosen"] = ((table["Model"] == "Random Forest") & (table["Trees"] == trees)
                       & (table["Max depth"] == ("No limit" if depth is None else depth)))
    table.to_csv(RESULTS_FILE, index=False)
    print(f"Saved comparison table to {RESULTS_FILE}")

    make_model_charts(rf, features, actual, predicted)
    save_model(rf, features, rf_scores)
    return rf


if __name__ == "__main__":
    run_price_model()

    print("\nPrice check example: used Dell, Core i7 12th Gen, 16GB, 512GB SSD, "
          "15.6 inch, listed at PKR 150,000")
    example = {"RAM_GB": 16, "Storage_GB": 512, "Storage_Type": "SSD", "CPU_Tier": 4,
               "CPU_Generation": 12, "GPU_Type": "Integrated", "GPU_VRAM_GB": 0,
               "Screen_Inches": 15.6, "Condition": "Used", "Brand": "Dell"}
    fair, label, diff = check_price(example, listed_price=150_000)
    print(f"  Estimated fair price: PKR {fair:,.0f}")
    print(f"  Listed price is {diff:+.1f}% compared with the estimate -> {label}")