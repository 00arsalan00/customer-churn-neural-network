from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


CATEGORICAL_COLUMNS = ["Gender", "Contract", "PaymentMethod"]
DROP_COLUMNS = ["Unnamed: 0", "CustomerID"]


def load_data(csv_path):
    """Load the churn dataset from a CSV file."""
    return pd.read_csv(csv_path)


def clean_data(df):
    """Remove columns that should not be used for learning."""
    columns_to_drop = [column for column in DROP_COLUMNS if column in df.columns]
    return df.drop(columns_to_drop, axis=1)


def encode_features(df):
    """Convert categorical text columns into numeric one-hot encoded columns."""
    return pd.get_dummies(
        df,
        columns=CATEGORICAL_COLUMNS,
        drop_first=True,
    )


def separate_features_and_label(df, target_column="Churn"):
    """Separate input features X from target label y."""
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    return X, y


def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """Split data into train/test sets and scale the feature values."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def prepare_data(csv_path):
    """Run the full preprocessing pipeline."""
    df = load_data(csv_path)
    df = clean_data(df)
    df_encoded = encode_features(df)
    X, y = separate_features_and_label(df_encoded)
    return split_and_scale_data(X, y)


def save_scaler(scaler, output_path):
    """Save the fitted scaler so future data can be transformed the same way."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, output_path)
