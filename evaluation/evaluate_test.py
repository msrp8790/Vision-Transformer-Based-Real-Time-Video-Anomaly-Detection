import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from utils.feature_dataset import VideoFeatureDataset
from models.temporal_model import TemporalAnomalyModel


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_SIZE = 768
HIDDEN_SIZE = 128
NUM_LAYERS = 1
NUM_CLASSES = 2

BATCH_SIZE = 8

DEVICE = torch.device("cpu")


# ============================================================
# PATHS
# ============================================================

TEST_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "test"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "best_gru_model.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("FINAL TEST EVALUATION")
print("=" * 60)

print(
    f"Device : {DEVICE}"
)

print(
    f"Model  : {MODEL_PATH}"
)


# ============================================================
# LOAD TEST DATASET
# ============================================================

print("\nLoading test dataset...")

test_dataset = VideoFeatureDataset(
    TEST_FEATURES
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(
    f"Test videos: {len(test_dataset)}"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading best GRU model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = TemporalAnomalyModel(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()

print("Best model loaded successfully.")

print(
    f"Validation F1 of selected model: "
    f"{checkpoint['best_valid_f1']:.4f}"
)


# ============================================================
# TEST INFERENCE
# ============================================================

all_predictions = []
all_labels = []

print("\nRunning inference on test set...")

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(
            features
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)


print("\nConfusion Matrix")
print(
    "Rows    = Actual"
)

print(
    "Columns = Predicted"
)

print(
    "              Normal  Anomaly"
)

print(
    f"Normal        {cm[0][0]:6d}  {cm[0][1]:7d}"
)

print(
    f"Anomaly       {cm[1][0]:6d}  {cm[1][1]:7d}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report")

report = classification_report(
    all_labels,
    all_predictions,
    target_names=[
        "Normal",
        "Anomaly"
    ],
    digits=4,
    zero_division=0
)

print(report)


# ============================================================
# SAVE TEXT RESULTS
# ============================================================

results_file = (
    RESULTS_DIR
    / "test_results.txt"
)

with open(
    results_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "VTAD FINAL TEST RESULTS\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Test videos: {len(test_dataset)}\n"
    )

    file.write(
        f"Accuracy: {accuracy:.4f}\n"
    )

    file.write(
        f"Precision: {precision:.4f}\n"
    )

    file.write(
        f"Recall: {recall:.4f}\n"
    )

    file.write(
        f"F1 Score: {f1:.4f}\n\n"
    )

    file.write(
        "Confusion Matrix\n"
    )

    file.write(
        str(cm)
    )

    file.write(
        "\n\nClassification Report\n"
    )

    file.write(
        report
    )


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 60)

print(
    "TEST EVALUATION COMPLETED"
)

print("=" * 60)

print(
    f"Results saved to:\n{results_file}"
)