from pathlib import Path

import joblib
import pandas as pd
from tensorflow.keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "churn_neural_network_model.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"


def predict_churn(customer_data):
    """Predict churn probability for one customer.

    customer_data should be a dictionary with the same raw feature names used
    during training.
    """
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    df = pd.DataFrame([customer_data])

    df_encoded = pd.get_dummies(
        df,
        columns=["Gender", "Contract", "PaymentMethod"],
        drop_first=True,
    )

    expected_columns = [
        "SeniorCitizen",
        "Tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Gender_Male",
        "Contract_One year",
        "Contract_Two year",
        "PaymentMethod_Credit card",
        "PaymentMethod_Electronic check",
        "PaymentMethod_Mailed check",
    ]

    df_encoded = df_encoded.reindex(columns=expected_columns, fill_value=0)
    customer_scaled = scaler.transform(df_encoded)

    churn_probability = model.predict(customer_scaled)[0][0]
    prediction = 1 if churn_probability > 0.5 else 0

    return churn_probability, prediction


if __name__ == "__main__":
    sample_customer = {
        "Gender": "Male",
        "SeniorCitizen": 0,
        "Tenure": 12,
        "MonthlyCharges": 70.5,
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "TotalCharges": 846.0,
    }

    probability, prediction = predict_churn(sample_customer)

    print("Churn probability:", probability)
    print("Prediction:", prediction)
