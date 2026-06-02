from pathlib import Path

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

from preprocess import prepare_data, save_scaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Bank_Churn_Classification_Dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_neural_network_model.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"


def build_model(input_size):
    """Create the final selected neural network model."""
    model = Sequential([
        Dense(16, activation="relu", input_shape=(input_size,)),
        Dense(8, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


def get_class_weights(y_train):
    """Compute class weights to handle class imbalance."""
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )

    return {
        0: class_weights[0],
        1: class_weights[1],
    }


def train():
    """Prepare data, train the final model, and save model plus scaler."""
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = prepare_data(DATA_PATH)

    model = build_model(input_size=X_train_scaled.shape[1])
    class_weights_dict = get_class_weights(y_train)

    history = model.fit(
        X_train_scaled,
        y_train,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        class_weight=class_weights_dict,
    )

    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    save_scaler(scaler, SCALER_PATH)

    return model, history, X_test_scaled, y_test


if __name__ == "__main__":
    train()
