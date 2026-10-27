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
)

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

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "best_gru_model.pth"
)

TEST_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "test"
)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("TEST THRESHOLD COMPARISON")
print("=" * 70)

dataset = VideoFeatureDataset(TEST_FEATURES)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print(f"Test videos: {len(dataset)}")


# ============================================================
# LOAD MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True,
)

model = TemporalAnomalyModel(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()


# ============================================================
# GET TEST PROBABILITIES
# ============================================================

all_labels = []
all_probabilities = []

with torch.no_grad():

    for features, labels in loader:

        features = features.to(DEVICE)

        outputs = model(features)

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )

        all_labels.extend(
            labels.tolist()
        )

        all_probabilities.extend(
            probabilities[:, 1]
            .cpu()
            .tolist()
        )


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_threshold(threshold):

    predictions = [
        1 if probability >= threshold else 0
        for probability in all_probabilities
    ]

    accuracy = accuracy_score(
        all_labels,
        predictions,
    )

    precision = precision_score(
        all_labels,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        predictions,
        zero_division=0,
    )

    cm = confusion_matrix(
        all_labels,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    normal_recall = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    false_positive_rate = (
        fp / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0
    )

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "normal_recall": normal_recall,
        "fpr": false_positive_rate,
        "fnr": false_negative_rate,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# ============================================================
# COMPARE 0.50 AND 0.65
# ============================================================

baseline = evaluate_threshold(0.50)
calibrated = evaluate_threshold(0.65)


print("\n" + "=" * 70)
print("TEST RESULTS")
print("=" * 70)

print(
    f"{'Metric':<22}"
    f"{'Threshold 0.50':>18}"
    f"{'Threshold 0.65':>18}"
)

print("-" * 70)

metrics = [
    ("Accuracy", "accuracy"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1 Score", "f1"),
    ("Normal Recall", "normal_recall"),
    ("False Positive Rate", "fpr"),
    ("False Negative Rate", "fnr"),
]

for name, key in metrics:

    print(
        f"{name:<22}"
        f"{baseline[key]:>18.4f}"
        f"{calibrated[key]:>18.4f}"
    )


# ============================================================
# CONFUSION MATRICES
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX — THRESHOLD 0.50")
print("=" * 70)

print("                Normal  Anomaly")
print(
    f"Actual Normal   {baseline['tn']:6d}"
    f"  {baseline['fp']:7d}"
)
print(
    f"Actual Anomaly  {baseline['fn']:6d}"
    f"  {baseline['tp']:7d}"
)


print("\n" + "=" * 70)
print("CONFUSION MATRIX — THRESHOLD 0.65")
print("=" * 70)

print("                Normal  Anomaly")
print(
    f"Actual Normal   {calibrated['tn']:6d}"
    f"  {calibrated['fp']:7d}"
)
print(
    f"Actual Anomaly  {calibrated['fn']:6d}"
    f"  {calibrated['tp']:7d}"
)


# ============================================================
# CHANGE
# ============================================================

print("\n" + "=" * 70)
print("CHANGE FROM 0.50 → 0.65")
print("=" * 70)

for name, key in metrics:

    change = (
        calibrated[key]
        - baseline[key]
    )

    print(
        f"{name:<22}: "
        f"{change:+.4f}"
    )


print("\n" + "=" * 70)
print("TEST THRESHOLD COMPARISON COMPLETED")
print("=" * 70)