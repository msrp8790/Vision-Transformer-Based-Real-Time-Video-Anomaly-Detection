import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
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

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "best_gru_model.pth"
)

VALID_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "valid"
)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("=" * 70)
print("VALIDATION THRESHOLD ANALYSIS")
print("=" * 70)

dataset = VideoFeatureDataset(
    VALID_FEATURES
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(f"Validation videos: {len(dataset)}")


# ============================================================
# LOAD MODEL
# ============================================================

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

model.to(DEVICE)
model.eval()

print(
    f"Best validation F1 from training: "
    f"{checkpoint['best_valid_f1']:.4f}"
)


# ============================================================
# GET ANOMALY PROBABILITIES
# ============================================================

all_labels = []
all_probabilities = []

with torch.no_grad():

    for features, labels in loader:

        features = features.to(DEVICE)

        outputs = model(features)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # Probability of anomaly = class 1
        anomaly_probabilities = (
            probabilities[:, 1]
            .cpu()
            .tolist()
        )

        all_probabilities.extend(
            anomaly_probabilities
        )

        all_labels.extend(
            labels.tolist()
        )


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

thresholds = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
]


results = []

print("\n" + "=" * 70)

print(
    f"{'Threshold':>10} "
    f"{'Precision':>10} "
    f"{'Recall':>10} "
    f"{'F1':>10} "
    f"{'Normal Recall':>14} "
    f"{'FPR':>10} "
    f"{'FNR':>10}"
)

print("-" * 70)


for threshold in thresholds:

    predictions = [
        1 if probability >= threshold else 0
        for probability in all_probabilities
    ]

    precision = precision_score(
        all_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        all_labels,
        predictions,
        labels=[0, 1]
    )

    true_negative = cm[0][0]
    false_positive = cm[0][1]
    false_negative = cm[1][0]
    true_positive = cm[1][1]

    normal_count = (
        true_negative + false_positive
    )

    anomaly_count = (
        false_negative + true_positive
    )

    normal_recall = (
        true_negative / normal_count
        if normal_count > 0
        else 0
    )

    false_positive_rate = (
        false_positive / normal_count
        if normal_count > 0
        else 0
    )

    false_negative_rate = (
        false_negative / anomaly_count
        if anomaly_count > 0
        else 0
    )

    results.append(
        {
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "normal_recall": normal_recall,
            "fpr": false_positive_rate,
            "fnr": false_negative_rate,
        }
    )

    print(
        f"{threshold:>10.2f} "
        f"{precision:>10.4f} "
        f"{recall:>10.4f} "
        f"{f1:>10.4f} "
        f"{normal_recall:>14.4f} "
        f"{false_positive_rate:>10.4f} "
        f"{false_negative_rate:>10.4f}"
    )


# ============================================================
# BEST THRESHOLDS
# ============================================================

best_f1 = max(
    results,
    key=lambda x: x["f1"]
)

best_balanced = max(
    results,
    key=lambda x: (
        x["f1"] + x["normal_recall"]
    ) / 2
)


print("\n" + "=" * 70)

print("BEST VALIDATION THRESHOLD BY F1")

print(
    f"Threshold      : "
    f"{best_f1['threshold']:.2f}"
)

print(
    f"Precision      : "
    f"{best_f1['precision']:.4f}"
)

print(
    f"Recall         : "
    f"{best_f1['recall']:.4f}"
)

print(
    f"F1             : "
    f"{best_f1['f1']:.4f}"
)

print(
    f"Normal Recall  : "
    f"{best_f1['normal_recall']:.4f}"
)

print(
    f"FPR            : "
    f"{best_f1['fpr']:.4f}"
)

print(
    f"FNR            : "
    f"{best_f1['fnr']:.4f}"
)


print("\n" + "=" * 70)

print("BEST BALANCED THRESHOLD")

print(
    f"Threshold      : "
    f"{best_balanced['threshold']:.2f}"
)

print(
    f"Precision      : "
    f"{best_balanced['precision']:.4f}"
)

print(
    f"Recall         : "
    f"{best_balanced['recall']:.4f}"
)

print(
    f"F1             : "
    f"{best_balanced['f1']:.4f}"
)

print(
    f"Normal Recall  : "
    f"{best_balanced['normal_recall']:.4f}"
)

print(
    f"FPR            : "
    f"{best_balanced['fpr']:.4f}"
)

print(
    f"FNR            : "
    f"{best_balanced['fnr']:.4f}"
)


print("\n" + "=" * 70)
print("THRESHOLD ANALYSIS COMPLETED")
print("=" * 70)