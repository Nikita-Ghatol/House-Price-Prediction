"""
House Price Prediction
Run from the project root:
    python src/train_model.py
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "house_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    data = pd.read_csv(DATA_PATH)
    target = "price"
    features = ["area_sqft", "bedrooms", "bathrooms", "location"]
    X = data[features]
    y = data[target]

    numeric_features = ["area_sqft", "bedrooms", "bathrooms"]
    categorical_features = ["location"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("House Price Prediction - Test Results")
    print(f"MAE : {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R2  : {r2:.3f}")

    model_path = MODEL_DIR / "house_price_model.joblib"
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")

    # Example prediction using the same input columns.
    sample = pd.DataFrame([{
        "area_sqft": 1200,
        "bedrooms": 2,
        "bathrooms": 2,
        "location": "Suburb"
    }])
    estimated_price = model.predict(sample)[0]
    print(f"Example estimated price: {estimated_price:,.0f}")

if __name__ == "__main__":
    main()
