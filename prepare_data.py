
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

DATA_DIR = Path(__file__).parent / "data"
SOURCE = Path(__file__).parent / "saps_q4_cleaned.csv"

NUMERIC_FEATURES = [
    "Q4_2022", "Q4_2023", "Q4_2024", "Q4_2025",
    "mean_3yr", "std_3yr", "trend", "yoy_2025",
]
CATEGORICAL_FEATURES = ["Province", "Crime_Category"]
TARGET = "Q4_2026"
SEED = 42


def evaluate(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main():
    DATA_DIR.mkdir(exist_ok=True)

    if not SOURCE.exists():
        raise SystemExit(
            f"Could not find {SOURCE.name}. Put the cleaned CSV next to this script."
        )

    print("Loading cleaned dataset ...")
    df = pd.read_csv(SOURCE)
    print(f"  {len(df):,} rows, {df['Station'].nunique():,} stations, "
          f"{df['Crime_Category'].nunique()} offence types")

    X = pd.get_dummies(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
    )
    y = df[TARGET]

    # Three-way split: 60 train / 20 validation / 20 test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=SEED)

    print(f"\nSplit: train {len(X_train):,} | validation {len(X_val):,} "
          f"| test {len(X_test):,}")

    # ---- Hyperparameter tuning on the validation set ----
    print("\nTuning Random Forest on the validation set ...")
    grid = [
        {"max_depth": 10, "min_samples_leaf": 1},
        {"max_depth": 10, "min_samples_leaf": 5},
        {"max_depth": 15, "min_samples_leaf": 2},
        {"max_depth": 20, "min_samples_leaf": 2},
        {"max_depth": None, "min_samples_leaf": 1},
    ]
    tuning = []
    for params in grid:
        model = RandomForestRegressor(
            n_estimators=100, random_state=SEED, n_jobs=-1, **params)
        model.fit(X_train, y_train)
        scores = evaluate(y_val, model.predict(X_val))
        tuning.append({
            "max_depth": params["max_depth"],
            "min_samples_leaf": params["min_samples_leaf"],
            **{f"val_{k}": v for k, v in scores.items()},
        })
        print(f"  depth={str(params['max_depth']):>4} "
              f"leaf={params['min_samples_leaf']} -> "
              f"val MAE {scores['mae']:.4f}  val RMSE {scores['rmse']:.4f}")

    tuning.sort(key=lambda r: r["val_mae"])
    best = tuning[0]
    best_depth = best["max_depth"]
    best_leaf = best["min_samples_leaf"]
    print(f"  selected on validation MAE: max_depth={best_depth}, "
          f"min_samples_leaf={best_leaf}")

    # ---- Final models ----
    print("\nTraining final models ...")
    linear = LinearRegression().fit(X_train, y_train)
    forest = RandomForestRegressor(
        n_estimators=200, max_depth=best_depth,
        min_samples_leaf=best_leaf, random_state=SEED, n_jobs=-1,
    ).fit(X_train, y_train)

    metrics = {
        "baseline": evaluate(y_test, X_test["Q4_2025"].values),
        "linear": evaluate(y_test, linear.predict(X_test)),
        "random_forest": evaluate(y_test, forest.predict(X_test)),
    }
    for name, m in metrics.items():
        print(f"  {name:<14} MAE {m['mae']:.4f}  RMSE {m['rmse']:.4f}  "
              f"R2 {m['r2']:.4f}")

    # ---- Cross-validation ----
    print("\nRunning 5-fold cross-validation ...")
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {}
    for name, model in [
        ("linear", LinearRegression()),
        ("random_forest", RandomForestRegressor(
            n_estimators=100, max_depth=best_depth,
            min_samples_leaf=best_leaf, random_state=SEED, n_jobs=-1)),
    ]:
        mae = -cross_val_score(model, X_temp, y_temp, cv=kf,
                               scoring="neg_mean_absolute_error", n_jobs=-1)
        r2 = cross_val_score(model, X_temp, y_temp, cv=kf,
                             scoring="r2", n_jobs=-1)
        cv[name] = {
            "mae_mean": float(mae.mean()), "mae_std": float(mae.std()),
            "r2_mean": float(r2.mean()), "r2_std": float(r2.std()),
        }
        print(f"  {name:<14} CV MAE {mae.mean():.4f} (sd {mae.std():.4f})")

    # ---- Predictions for every row ----
    print("\nGenerating predictions ...")
    df["predicted"] = forest.predict(X)
    df["actual"] = df[TARGET]
    df["previous"] = df["Q4_2025"]
    df["actual_change"] = df["actual"] - df["previous"]
    df["model_error"] = df["predicted"] - df["actual"]
    df["abs_error"] = df["model_error"].abs()

    out_cols = [
        "Station", "District", "Province", "Crime_Category",
        "Q4_2022", "Q4_2023", "Q4_2024", "Q4_2025",
        "predicted", "actual", "previous",
        "actual_change", "model_error", "abs_error",
        "trend", "yoy_2025",
    ]
    df[out_cols].to_csv(DATA_DIR / "predictions.csv", index=False)

    # ---- Station-level rollup ----
    station = (
        df.groupby(["Station", "District", "Province"])
          .agg(
              predicted=("predicted", "sum"),
              actual=("actual", "sum"),
              previous=("previous", "sum"),
              offence_types=("Crime_Category", "nunique"),
          )
          .reset_index()
    )
    station["actual_change"] = station["actual"] - station["previous"]
    station["actual_change_pct"] = np.where(
        station["previous"] > 0,
        station["actual_change"] / station["previous"] * 100, 0.0)
    station["model_error"] = station["predicted"] - station["actual"]
    station["model_error_pct"] = np.where(
        station["actual"] > 0,
        station["model_error"] / station["actual"] * 100, 0.0)
    station = station.sort_values("predicted", ascending=False)
    station["rank"] = range(1, len(station) + 1)
    station.to_csv(DATA_DIR / "station_summary.csv", index=False)

    # ---- Persist the trained model ----
    # Compressed because an uncompressed forest of this size is about
    # 14 MB; compress=3 brings it to roughly 3.5 MB with no measurable
    # cost at load time.
    print("\nSaving the trained model ...")
    joblib.dump(forest, DATA_DIR / "model.pkl.gz", compress=3)

    # The model expects features in exactly this order. A Random Forest
    # knows positions, not column names, so a row built in a different
    # order returns a confident wrong answer with no error raised.
    feature_spec = {
        "columns": list(X.columns),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "provinces": sorted(df["Province"].unique().tolist()),
        "crime_categories": sorted(df["Crime_Category"].unique().tolist()),
        "sklearn_version": sklearn.__version__,
    }
    with open(DATA_DIR / "feature_columns.json", "w") as f:
        json.dump(feature_spec, f, indent=2)

    size_mb = (DATA_DIR / "model.pkl.gz").stat().st_size / 1e6
    print(f"  model.pkl.gz  {size_mb:.1f} MB "
          f"(scikit-learn {sklearn.__version__})")

    # ---- Accuracy by station size, for the dashboard's honesty panel ----
    by_size = []
    ranked_by_actual = station.sort_values("actual", ascending=False)
    for label, subset in [
        ("Top 20 busiest", ranked_by_actual.head(20)),
        ("Top 100 busiest", ranked_by_actual.head(100)),
        ("All stations", ranked_by_actual),
    ]:
        by_size.append({
            "group": label,
            "stations": len(subset),
            "mean_error_pct": float(subset["model_error_pct"].mean()),
            "mean_abs_error": float(subset["model_error"].abs().mean()),
        })

    # ---- Results file ----
    importance = pd.Series(
        forest.feature_importances_, index=X.columns).nlargest(12)

    results = {
        "metrics": metrics,
        "cross_validation": cv,
        "tuning": tuning,
        "best_params": {
            "n_estimators": 200,
            "max_depth": best_depth,
            "min_samples_leaf": best_leaf,
        },
        "feature_importance": {k: float(v) for k, v in importance.items()},
        "accuracy_by_station_size": by_size,
        "splits": {
            "train": len(X_train), "validation": len(X_val),
            "test": len(X_test), "features": int(X.shape[1]),
        },
        "dataset": {
            "rows": len(df),
            "stations": int(df["Station"].nunique()),
            "districts": int(df["District"].nunique()),
            "provinces": int(df["Province"].nunique()),
            "offences": int(df["Crime_Category"].nunique()),
        },
    }
    with open(DATA_DIR / "model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Wrote five files to {DATA_DIR}/")
    print(f"  predictions.csv       {len(df):,} rows")
    print(f"  station_summary.csv   {len(station):,} rows")
    print("  model_results.json")
    print("  model.pkl.gz")
    print("  feature_columns.json")


if __name__ == "__main__":
    main()