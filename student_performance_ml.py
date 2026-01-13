import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    print("Script started")

    # Paths (fixed using BASE_DIR)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    data_path = os.path.join(BASE_DIR, "data", "student_performance_dataset.csv")
    output_dir = os.path.join(BASE_DIR, "output")
    graphs_dir = os.path.join(output_dir, "graphs")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)

    # -----------------------------
    # Task 1: Load Dataset
    # -----------------------------
    print("Loading dataset from:", data_path)

    if not os.path.exists(data_path):
        print("\nFile not found:", data_path)
        data_folder = os.path.join(BASE_DIR, "data")
        if os.path.exists(data_folder):
            print("Files available inside data folder:", os.listdir(data_folder))
        else:
            print("Data folder not found:", data_folder)
        return

    df = pd.read_csv(data_path)

    print("\nDataset loaded successfully")
    print("Dataset shape:", df.shape)
    print("Columns:", list(df.columns))

    # -----------------------------
    # Task 2: Cleaning + Labelling
    # -----------------------------
    print("\nMissing values before cleaning:\n", df.isnull().sum())
    print("\nDuplicate rows before cleaning:", df.duplicated().sum())

    df = df.drop_duplicates()

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    print("\nMissing values after cleaning:\n", df.isnull().sum())
    print("Duplicate rows after cleaning:", df.duplicated().sum())

    cleaned_path = os.path.join(output_dir, "cleaned_data.csv")
    df.to_csv(cleaned_path, index=False)
    print("\nCleaned dataset saved to:", cleaned_path)

    # -----------------------------
    # Task 3: Delete old graphs
    # -----------------------------
    old_pngs = glob.glob(os.path.join(graphs_dir, "*.png"))
    for f in old_pngs:
        os.remove(f)

    print("\nOld graph images deleted (if any).")

    # -----------------------------
    # Task 3: Heatmap Graph
    # -----------------------------
    plt.figure(figsize=(12, 6))
    plt.imshow(df.corr(), aspect="auto")
    plt.colorbar()
    plt.title("Correlation Heatmap")
    heatmap_path = os.path.join(graphs_dir, "heatmap.png")
    plt.savefig(heatmap_path)
    plt.close()
    print("Saved:", heatmap_path)

    # -----------------------------
    # Task 3: Target selection
    # -----------------------------
    target = df.columns[-1]
    print("\nTarget column selected:", target)

    # -----------------------------
    # Task 3: Distribution Graph
    # -----------------------------
    plt.figure(figsize=(7, 4))
    plt.hist(df[target], bins=20)
    plt.title(f"Distribution of {target}")
    plt.xlabel(target)
    plt.ylabel("Count")
    dist_path = os.path.join(graphs_dir, "distribution.png")
    plt.savefig(dist_path)
    plt.close()
    print("Saved:", dist_path)

    # -----------------------------
    # Task 3: ML Model Training
    # -----------------------------
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\nModel evaluation results")
    print("MAE :", mae)
    print("RMSE:", rmse)
    print("R2  :", r2)

    # -----------------------------
    # Task 3: Feature importance graph
    # -----------------------------
    feat_imp = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(8, 5))
    plt.bar(feat_imp["Feature"][:10], feat_imp["Importance"][:10])
    plt.xticks(rotation=45)
    plt.title("Top 10 Feature Importance")
    plt.tight_layout()
    fi_path = os.path.join(graphs_dir, "feature_importance.png")
    plt.savefig(fi_path)
    plt.close()
    print("Saved:", fi_path)

    print("\nTop 10 important features:\n")
    print(feat_imp.head(10))


if __name__ == "__main__":
    main()
