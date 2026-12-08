"""Member 2: predict a laptop's price level with a Decision Tree."""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

from data_module import load_clean_data
from price_module import RANDOM_SEED, TEST_SIZE

MODEL_FILE = os.path.join("models", "price_level_model.joblib")
RESULTS_FILE = os.path.join("models", "price_level_results.csv")
CHART_DIR = "charts"
LEVELS = ["Basic", "Mid-Range", "Premium"]

# Settings to compare (proposal Section 6)
MAX_DEPTHS = [3, 5, 7, None]   # None means no limit
SPLIT_RULES = ["gini", "entropy"]

# Inputs of the model. Price is not here, because the level is made from it.
FEATURES = [
    "RAM_GB",
    "Storage_GB",
    "Storage_Type_Code",
    "CPU_Tier",
    "CPU_Generation",
    "GPU_Type_Code",
    "GPU_VRAM_GB",
    "Condition_Code",
]


def load_model_data():
    """Load all laptops from the clean data."""
    return load_clean_data()


def find_price_limits(train_prices):
    """The two prices that separate the three levels."""
    low = train_prices.quantile(0.33)
    high = train_prices.quantile(0.67)
    return low, high


def price_level(price, low, high):
    """Give one price its level."""
    if price <= low:
        return "Basic"
    if price <= high:
        return "Mid-Range"
    return "Premium"


def prepare_data():
    """Split the laptops 80/20, then label them."""
    df = load_model_data()
    train, test = train_test_split(df, test_size=TEST_SIZE,
                                   random_state=RANDOM_SEED)

    # Limits come from the training laptops only, so the test data stays unseen.
    low, high = find_price_limits(train["Price_PKR"])

    y_train = train["Price_PKR"].apply(price_level, args=(low, high))
    y_test = test["Price_PKR"].apply(price_level, args=(low, high))

    return train[FEATURES], test[FEATURES], y_train, y_test, (low, high)


def compare_settings(X_train, y_train):
    """Score all 8 settings with 5-fold cross-validation on the training data."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    for depth in MAX_DEPTHS:
        for rule in SPLIT_RULES:
            tree = DecisionTreeClassifier(max_depth=depth, criterion=rule,
                                          random_state=RANDOM_SEED)
            scores = cross_validate(tree, X_train, y_train, cv=folds,
                                    scoring=["accuracy", "f1_macro"])
            rows.append({
                "Max depth": "No limit" if depth is None else depth,
                "Split rule": rule,
                "CV accuracy": round(scores["test_accuracy"].mean(), 3),
                "CV F1": round(scores["test_f1_macro"].mean(), 3),
            })
    return pd.DataFrame(rows)


def train_best_tree(X_train, y_train, table):
    """Train the final tree with the setting that had the highest accuracy."""
    best = table.loc[table["CV accuracy"].idxmax()]
    depth = None if best["Max depth"] == "No limit" else int(best["Max depth"])
    tree = DecisionTreeClassifier(max_depth=depth, criterion=best["Split rule"],
                                  random_state=RANDOM_SEED)
    tree.fit(X_train, y_train)
    return tree


def evaluate(tree, X_test, y_test):
    """Test the tree on laptops it has never seen."""
    predicted = tree.predict(X_test)
    scores = {
        "Accuracy": accuracy_score(y_test, predicted),
        "F1": f1_score(y_test, predicted, average="macro"),
    }
    matrix = confusion_matrix(y_test, predicted, labels=LEVELS)
    return scores, matrix


def make_charts(tree, matrix, out_dir=CHART_DIR):
    os.makedirs(out_dir, exist_ok=True)

    # Chart 8: confusion matrix
    display = ConfusionMatrixDisplay(matrix, display_labels=LEVELS)
    display.plot(cmap="Blues", colorbar=False)
    plt.title("Decision Tree: actual vs predicted level (test data)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "8_confusion_matrix.png"), dpi=120)
    plt.close()

    # Chart 9: top 3 levels of the tree (the whole tree is too big to read)
    plt.figure(figsize=(22, 9))
    plot_tree(tree, max_depth=3, feature_names=FEATURES,
              class_names=list(tree.classes_), filled=True, rounded=True,
              impurity=False, fontsize=9)
    plt.title("Decision Tree: first 3 levels of questions")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "9_decision_tree.png"), dpi=120)
    plt.close()


def save_model(tree, limits, scores, matrix, path=MODEL_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"model": tree, "features": FEATURES, "limits": limits,
                 "test_scores": scores, "confusion_matrix": matrix}, path)


def load_model(path=MODEL_FILE):
    return joblib.load(path)


def make_row(specs):
    """Turn the user's choices into one row with the model's 8 inputs.
    specs is a dict, for example:
    {"RAM_GB": 16, "Storage_GB": 512, "Storage_Type": "SSD", "CPU_Tier": 4,
     "CPU_Generation": 12, "GPU_Type": "Integrated", "GPU_VRAM_GB": 0,
     "Condition": "Used"}"""
    dedicated = specs["GPU_Type"] == "Dedicated"
    row = {
        "RAM_GB": specs["RAM_GB"],
        "Storage_GB": specs["Storage_GB"],
        "Storage_Type_Code": 1 if specs["Storage_Type"] == "SSD" else 0,
        "CPU_Tier": specs["CPU_Tier"],
        "CPU_Generation": specs["CPU_Generation"],
        "GPU_Type_Code": 1 if dedicated else 0,
        "GPU_VRAM_GB": specs["GPU_VRAM_GB"] if dedicated else 0,
        "Condition_Code": 1 if specs["Condition"] == "New" else 0,
    }
    return pd.DataFrame([row])[FEATURES]


def predict_level(specs, saved):
    """Return "Basic", "Mid-Range" or "Premium"."""
    return saved["model"].predict(make_row(specs))[0]


# Plain names for the rules shown on the web page
NUMBER_NAMES = {
    "RAM_GB": "RAM (GB)",
    "Storage_GB": "Storage (GB)",
    "CPU_Tier": "Processor tier",
    "CPU_Generation": "Processor generation",
    "GPU_VRAM_GB": "Graphics memory (GB)",
}
CODE_NAMES = {   # column: (name, meaning of 0, meaning of 1)
    "Storage_Type_Code": ("Storage type", "HDD", "SSD"),
    "GPU_Type_Code": ("Graphics", "Integrated", "Dedicated"),
    "Condition_Code": ("Condition", "Used", "New"),
}


def explain_rules(specs, saved):
    """List the questions the tree asked for this laptop, in order."""
    row = make_row(specs)
    tree = saved["model"]
    rules = []
    for node in tree.decision_path(row).indices:
        if tree.tree_.children_left[node] == -1:   # last box: no more questions
            continue
        column = FEATURES[tree.tree_.feature[node]]
        limit = tree.tree_.threshold[node]
        value = row[column].iloc[0]
        if column in CODE_NAMES:
            name, zero, one = CODE_NAMES[column]
            rules.append(f"{name} is {one if value == 1 else zero}")
        else:
            side = "at most" if value <= limit else "more than"
            rules.append(f"{NUMBER_NAMES[column]} is {value:g}, "
                         f"which is {side} {limit:g}")
    return rules


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, (low, high) = prepare_data()

    print(f"Training laptops: {len(X_train)}   Testing laptops: {len(X_test)}")
    print(f"Basic     : up to PKR {low:,.0f}")
    print(f"Mid-Range : above PKR {low:,.0f} up to PKR {high:,.0f}")
    print(f"Premium   : above PKR {high:,.0f}")
    print("\nLaptops per level (training):")
    print(y_train.value_counts().to_string())
    print("\nLaptops per level (testing):")
    print(y_test.value_counts().to_string())

    print("\nComparing settings (5-fold cross-validation on training data):")
    table = compare_settings(X_train, y_train)
    print(table.to_string(index=False))

    tree = train_best_tree(X_train, y_train, table)
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    table.to_csv(RESULTS_FILE, index=False)
    scores, matrix = evaluate(tree, X_test, y_test)
    make_charts(tree, matrix)
    save_model(tree, (low, high), scores, matrix)

    print(f"\nBest setting: max depth {tree.max_depth or 'No limit'}, "
          f"split rule {tree.criterion}")
    print(f"\nTest results ({len(X_test)} unseen laptops):")
    print(f"  Accuracy: {scores['Accuracy']:.3f}")
    print(f"  F1 score: {scores['F1']:.3f}")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(matrix, index=LEVELS, columns=LEVELS).to_string())
    print(f"\nSaved charts 8 and 9 in {CHART_DIR}/")
    print(f"Saved the model to {MODEL_FILE}")
    print(f"Saved the comparison table to {RESULTS_FILE}")
