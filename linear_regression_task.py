import argparse
import os
import sys
import warnings
print("SCRIPT STARTED")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Optional VIF calculation
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    _HAS_STATSMODELS = True
except Exception:
    _HAS_STATSMODELS = False


def load_data(path):
    if not os.path.exists(path):
        print(f"ERROR: Data file not found: {path}")
        sys.exit(1)
    df = pd.read_csv(path)
    return df


def build_preprocessor(X):
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # numeric pipeline: median imputer + scaler
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    # categorical pipeline: most-frequent imputer + one-hot (ignore unknowns)
    # Use sparse_output if available in this sklearn; fallback to sparse=False
    ohe_kwargs = {"handle_unknown": "ignore"}
    try:
        # sklearn >=1.2
        OneHotEncoder(sparse_output=False, **ohe_kwargs)
        ohe = OneHotEncoder(sparse_output=False, **ohe_kwargs)
    except TypeError:
        ohe = OneHotEncoder(sparse=False, **ohe_kwargs)

    categorical_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )

    return preprocessor, num_cols, cat_cols


def train_and_evaluate(df, target_col, test_size=0.2, random_state=42, save_model="linear_regression_pipeline.joblib"):
    if target_col not in df.columns:
        print(f"ERROR: target column '{target_col}' not in dataset columns.")
        print("Available columns:", df.columns.tolist())
        sys.exit(1)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Quick EDA prints
    print("Dataset shape:", df.shape)
    print("Target distribution (first 5):")
    print(y.head())
    print("\nMissing values per column (top 20):")
    print(df.isnull().sum().sort_values(ascending=False).head(20))

    # Build preprocessor
    preprocessor, num_cols, cat_cols = build_preprocessor(X)

    # Full pipeline
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # Fit
    print("\nFitting pipeline...")
    pipeline.fit(X_train, y_train)
    print("Model trained.")

    # Predict & evaluate
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nEvaluation on test set:")
    print(f"MAE : {mae:.4f}")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2 : {r2:.4f}")

    # Plots
    plot_actual_vs_predicted(y_test, y_pred)
    plot_residuals(y_test, y_pred)

    # Save model
    if save_model:
        joblib.dump(pipeline, save_model)
        print(f"\nSaved trained pipeline to: {save_model}")

    # Print top coefficients (if linear model)
    try:
        reg = pipeline.named_steps["regressor"]
        pre = pipeline.named_steps["preprocessor"]

        # Try to get feature names from preprocessor
        feature_names = []
        # numeric names
        feature_names.extend(num_cols)
        # categorical names from OneHotEncoder
        if cat_cols:
            try:
                cat_transformer = pre.named_transformers_["cat"]
                ohe = cat_transformer.named_steps["ohe"]
                cat_names = ohe.get_feature_names_out(cat_cols).tolist()
                feature_names.extend(cat_names)
            except Exception:
                # fallback: create generic names
                feature_names.extend([f"cat_{i}" for i in range(len(ohe.categories_))])

        coefs = reg.coef_
        if len(coefs) == len(feature_names):
            coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefs})
            coef_df["abs_coef"] = coef_df["coefficient"].abs()
            coef_df = coef_df.sort_values("abs_coef", ascending=False)
            print("\nTop 12 features by absolute coefficient:")
            print(coef_df.head(12).drop(columns=["abs_coef"]).to_string(index=False))
        else:
            # If mismatch (e.g., remainder columns dropped), print top by magnitude without names
            print("\nModel coefficients (top 20 by magnitude) -- feature names unavailable or mismatch:")
            top_idx = np.argsort(np.abs(coefs))[::-1][:20]
            for i in top_idx:
                print(f"coef[{i}] = {coefs[i]:.6f}")
    except Exception as e:
        print("\nCould not extract coefficients:", str(e))

    # Optional: VIF for numeric columns
    if _HAS_STATSMODELS and len(num_cols) >= 2:
        try:
            print("\nCalculating VIF for numeric features (may take a moment)...")
            X_num = df[num_cols].copy().fillna(0).astype(float)
            vif_data = pd.DataFrame()
            vif_data["feature"] = X_num.columns
            vif_data["VIF"] = [variance_inflation_factor(X_num.values, i) for i in range(X_num.shape[1])]
            print("\nVIF (descending):")
            print(vif_data.sort_values("VIF", ascending=False).to_string(index=False))
        except Exception as e:
            print("VIF calculation failed:", str(e))
    else:
        if not _HAS_STATSMODELS:
            print("\n(statsmodels not installed) To compute VIF, install statsmodels: pip install statsmodels")
    return pipeline


def plot_actual_vs_predicted(y_true, y_pred, fname="actual_vs_predicted.png"):
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    minv = min(y_true.min(), y_pred.min())
    maxv = max(y_true.max(), y_pred.max())
    plt.plot([minv, maxv], [minv, maxv], "k--", linewidth=1)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved plot: {fname}")


def plot_residuals(y_true, y_pred, fname="residuals.png"):
    residuals = y_true - y_pred
    plt.figure(figsize=(7, 6))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("Predicted")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title("Residuals vs Predicted")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved plot: {fname}")


def parse_args():
    p = argparse.ArgumentParser(description="Linear Regression Task (single-file script)")
    p.add_argument("--data", "-d", default="housing.csv", help="CSV data file (default: housing.csv)")
    p.add_argument("--target", "-t", default="Price", help="Target column name (default: Price)")
    p.add_argument("--test-size", type=float, default=0.2, help="Test set fraction (default: 0.2)")
    p.add_argument("--random-state", type=int, default=42, help="Random state for reproducibility")
    p.add_argument("--save-model", default="linear_regression_pipeline.joblib", help="Filename for saved pipeline")
    return p.parse_args()


def main():
    args = parse_args()
    df = load_data(args.data)
    pipeline = train_and_evaluate(df, args.target, test_size=args.test_size, random_state=args.random_state, save_model=args.save_model)
    print("\nDone.")


if __name__ == "__main__":
    main()
