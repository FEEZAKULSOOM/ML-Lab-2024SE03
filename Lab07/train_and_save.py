import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "pakistan_used_cars_clean.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_MODELS = [
    "Mehran VXR",
    "Alto",
    "Cultus VXR",
    "City IVTEC",
    "Civic VTi Oriel Prosmatec",
    "Corolla GLI",
]

DISPLAY_MODELS = [
    "Alto",
    "Mehran VXR",
    "Cultus VXR",
    "City IVTEC",
    "Civic",
    "Corolla GLI",
]


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(csv_path)
    cars = df[
        (df["Model"].isin(TARGET_MODELS))
        & (df["Transaction Type"] == "Cash")
        & (df["Year"].between(2005, 2018))
        & (df["Fuel"].isin(["Petrol", "CNG"]))
        & (df["Price_lakh"].between(1, 40))
        & (df["KMs Driven"].between(1000, 300000))
    ].copy()

    cars["Model"] = cars["Model"].replace({"Civic VTi Oriel Prosmatec": "Civic"})
    cars["KM_k"] = cars["KMs Driven"] / 1000.0
    cars["CNG"] = (cars["Fuel"] == "CNG").astype(int)
    ref_year = int((cars["Year"] + cars["Age"]).mode()[0])
    return cars, ref_year


def main() -> None:
    cars, ref_year = load_and_clean_data(DATA_PATH)

    X = pd.get_dummies(
        cars[["Age", "KM_k", "CNG", "Model"]],
        columns=["Model"],
        drop_first=True,
        dtype=int,
    )
    y = cars["Price_lakh"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    test_preds = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, test_preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
    r2 = float(r2_score(y_test, test_preds))

    print(f"Filtered dataset shape: {cars.shape}")
    print(f"Reference year:         {ref_year}")
    print(f"Test MAE:               {mae:.4f} lakh")
    print(f"Test RMSE:              {rmse:.4f} lakh")
    print(f"Test R2:                {r2:.4f}")
    print(f"Intercept (b0):         {model.intercept_:.4f}")
    for col, coef in zip(X.columns, model.coef_):
        print(f"  {col:20s}: {coef:+.6f}")

    # Save trained model using joblib.dump
    model_file = ARTIFACTS_DIR / "model_joblib.joblib"
    joblib.dump(model, model_file)

    # Verify reload
    reloaded = joblib.load(model_file)
    assert np.allclose(model.predict(X_test), reloaded.predict(X_test))

    # Save exact Lab 06 equation & feature metadata for backend & frontend display
    coef_map = {col: float(coef) for col, coef in zip(X.columns, model.coef_)}
    logic_meta = {
        "serializer": "joblib",
        "baseline_model": "Alto",
        "drop_first": True,
        "random_state": 42,
        "test_size": 0.20,
        "ref_year": ref_year,
        "allowed_years": [2005, 2018],
        "allowed_kms": [1000, 300000],
        "models": DISPLAY_MODELS,
        "feature_columns": list(X.columns),
        "intercept": float(model.intercept_),
        "coefficients": coef_map,
        "metrics": {
            "test_mae_lakh": round(mae, 4),
            "test_rmse_lakh": round(rmse, 4),
            "test_r2": round(r2, 4),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        },
    }

    (ARTIFACTS_DIR / "model_logic.json").write_text(
        json.dumps(logic_meta, indent=2), encoding="utf-8"
    )
    print(f"Saved {model_file} and {ARTIFACTS_DIR / 'model_logic.json'}")


if __name__ == "__main__":
    main()