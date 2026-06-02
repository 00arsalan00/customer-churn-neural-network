from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from preprocess import prepare_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Bank_Churn_Classification_Dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_neural_network_model.keras"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def evaluate(threshold=0.5):
    """Evaluate the saved model and write output files."""
    _, X_test_scaled, _, y_test, _ = prepare_data(DATA_PATH)
    model = load_model(MODEL_PATH)

    y_pred_prob = model.predict(X_test_scaled)
    y_pred = (y_pred_prob > threshold).astype("int32")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Final Model")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
    plt.close()

    report = classification_report(y_test, y_pred)
    with open(OUTPUT_DIR / "classification_report.txt", "w") as file:
        file.write(report)

    print(cm)
    print(report)


if __name__ == "__main__":
    evaluate()
