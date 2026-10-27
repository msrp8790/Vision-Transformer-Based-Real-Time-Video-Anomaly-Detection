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


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def analyze_split(
    split_name,
    feature_directory,
    model
):

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} ANALYSIS")
    print("=" * 60)

    dataset = VideoFeatureDataset(
        feature_directory
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(DEVICE)

            outputs = model(
                features
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(
                labels.tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            # Probability of class 1 = anomaly
            all_probabilities.extend(
                probabilities[:, 1]
                .cpu()
                .tolist()
            )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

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

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    # --------------------------------------------------------
    # Counts
    # --------------------------------------------------------

    actual_normal = all_labels.count(0)
    actual_anomaly = all_labels.count(1)

    predicted_normal = all_predictions.count(0)
    predicted_anomaly = all_predictions.count(1)

    true_negative = cm[0][0]
    false_positive = cm[0][1]
    false_negative = cm[1][0]
    true_positive = cm[1][1]

    # --------------------------------------------------------
    # False Positive / Negative Rates
    # --------------------------------------------------------

    false_positive_rate = (
        false_positive / actual_normal
        if actual_normal > 0
        else 0
    )

    false_negative_rate = (
        false_negative / actual_anomaly
        if actual_anomaly > 0
        else 0
    )

    # --------------------------------------------------------
    # Probability statistics
    # --------------------------------------------------------

    normal_probabilities = [
        probability
        for probability, label
        in zip(
            all_probabilities,
            all_labels
        )
        if label == 0
    ]

    anomaly_probabilities = [
        probability
        for probability, label
        in zip(
            all_probabilities,
            all_labels
        )
        if label == 1
    ]

    print(
        f"\nVideos              : {len(dataset)}"
    )

    print(
        f"Actual Normal       : {actual_normal}"
    )

    print(
        f"Actual Anomaly      : {actual_anomaly}"
    )

    print(
        f"Predicted Normal    : {predicted_normal}"
    )

    print(
        f"Predicted Anomaly   : {predicted_anomaly}"
    )

    print("\nMetrics")

    print(
        f"Accuracy            : {accuracy:.4f}"
    )

    print(
        f"Precision           : {precision:.4f}"
    )

    print(
        f"Recall              : {recall:.4f}"
    )

    print(
        f"F1 Score            : {f1:.4f}"
    )

    print("\nConfusion Matrix")

    print(
        "                  Predicted"
    )

    print(
        "                Normal  Anomaly"
    )

    print(
        f"Actual Normal    {true_negative:5d}"
        f" {false_positive:7d}"
    )

    print(
        f"Actual Anomaly   {false_negative:5d}"
        f" {true_positive:7d}"
    )

    print("\nError Rates")

    print(
        f"False Positive Rate: "
        f"{false_positive_rate:.4f}"
    )

    print(
        f"False Negative Rate: "
        f"{false_negative_rate:.4f}"
    )

    if normal_probabilities:

        print(
            "\nNormal-video anomaly probability"
        )

        print(
            f"Minimum : "
            f"{min(normal_probabilities):.4f}"
        )

        print(
            f"Maximum : "
            f"{max(normal_probabilities):.4f}"
        )

        print(
            f"Average : "
            f"{sum(normal_probabilities) / len(normal_probabilities):.4f}"
        )

    if anomaly_probabilities:

        print(
            "\nAnomaly-video anomaly probability"
        )

        print(
            f"Minimum : "
            f"{min(anomaly_probabilities):.4f}"
        )

        print(
            f"Maximum : "
            f"{max(anomaly_probabilities):.4f}"
        )

        print(
            f"Average : "
            f"{sum(anomaly_probabilities) / len(anomaly_probabilities):.4f}"
        )


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("BASELINE MODEL ANALYSIS")
print("=" * 60)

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
    f"Best validation F1: "
    f"{checkpoint['best_valid_f1']:.4f}"
)


# ============================================================
# VALIDATION
# ============================================================

VALID_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "valid"
)

analyze_split(
    "Validation",
    VALID_FEATURES,
    model
)


# ============================================================
# TEST
# ============================================================

TEST_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "test"
)

analyze_split(
    "Test",
    TEST_FEATURES,
    model
)


print("\n" + "=" * 60)
print("BASELINE ANALYSIS COMPLETED")
print("=" * 60)