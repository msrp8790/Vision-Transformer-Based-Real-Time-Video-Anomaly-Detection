import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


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

BATCH_SIZE = 8
NUM_EPOCHS = 10
LEARNING_RATE = 0.001

INPUT_SIZE = 768
HIDDEN_SIZE = 128
NUM_LAYERS = 1
NUM_CLASSES = 2

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")

print("=" * 60)
print("GRU TRAINING")
print("=" * 60)

print(f"Device       : {DEVICE}")
print(f"Batch size   : {BATCH_SIZE}")
print(f"Epochs       : {NUM_EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Random seed  : {RANDOM_SEED}")


# ============================================================
# DATASET PATHS
# ============================================================

TRAIN_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "train"
)

VALID_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "valid"
)


# ============================================================
# DATASETS
# ============================================================

print("\nLoading datasets...")

train_dataset = VideoFeatureDataset(
    TRAIN_FEATURES
)

valid_dataset = VideoFeatureDataset(
    VALID_FEATURES
)

print(
    f"Training videos  : {len(train_dataset)}"
)

print(
    f"Validation videos: {len(valid_dataset)}"
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

# Training distribution:
# Normal  = 100
# Anomaly = 560

normal_count = 100
anomaly_count = 560
total_count = normal_count + anomaly_count

normal_weight = (
    total_count /
    (2 * normal_count)
)

anomaly_weight = (
    total_count /
    (2 * anomaly_count)
)

class_weights = torch.tensor(
    [
        normal_weight,
        anomaly_weight
    ],
    dtype=torch.float32
).to(DEVICE)


print("\nClass weights:")

print(
    f"Normal  : {normal_weight:.4f}"
)

print(
    f"Anomaly : {anomaly_weight:.4f}"
)


# ============================================================
# MODEL
# ============================================================

model = TemporalAnomalyModel(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES
)

model = model.to(DEVICE)


print("\nModel:")
print(model)


# ============================================================
# LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# SAVE DIRECTORY
# ============================================================

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "trained"
)

MODEL_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)

BEST_MODEL_PATH = (
    MODEL_DIRECTORY
    / "best_gru_model.pth"
)


# ============================================================
# TRAINING HISTORY
# ============================================================

history = {
    "train_loss": [],
    "valid_loss": [],
    "train_accuracy": [],
    "valid_accuracy": [],
    "train_precision": [],
    "valid_precision": [],
    "train_recall": [],
    "valid_recall": [],
    "train_f1": [],
    "valid_f1": [],
}


best_valid_f1 = -1.0


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(
            features
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * features.size(0)
        )

        predictions = (
            torch.argmax(
                outputs,
                dim=1
            )
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )

    epoch_loss = (
        running_loss
        / len(train_dataset)
    )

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

    return (
        epoch_loss,
        accuracy,
        precision,
        recall,
        f1
    )


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate():

    model.eval()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for features, labels in valid_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(
                features
            )

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * features.size(0)
            )

            predictions = (
                torch.argmax(
                    outputs,
                    dim=1
                )
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    epoch_loss = (
        running_loss
        / len(valid_dataset)
    )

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

    return (
        epoch_loss,
        accuracy,
        precision,
        recall,
        f1
    )


# ============================================================
# TRAINING LOOP
# ============================================================

print("\nStarting training...\n")

training_start = time.time()

for epoch in range(NUM_EPOCHS):

    epoch_start = time.time()

    (
        train_loss,
        train_accuracy,
        train_precision,
        train_recall,
        train_f1
    ) = train_one_epoch()

    (
        valid_loss,
        valid_accuracy,
        valid_precision,
        valid_recall,
        valid_f1
    ) = validate()

    history["train_loss"].append(
        train_loss
    )

    history["valid_loss"].append(
        valid_loss
    )

    history["train_accuracy"].append(
        train_accuracy
    )

    history["valid_accuracy"].append(
        valid_accuracy
    )

    history["train_precision"].append(
        train_precision
    )

    history["valid_precision"].append(
        valid_precision
    )

    history["train_recall"].append(
        train_recall
    )

    history["valid_recall"].append(
        valid_recall
    )

    history["train_f1"].append(
        train_f1
    )

    history["valid_f1"].append(
        valid_f1
    )

    # Save best model according to validation F1.
    if valid_f1 > best_valid_f1:

        best_valid_f1 = valid_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_size": INPUT_SIZE,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "num_classes": NUM_CLASSES,
                "num_frames": 16,
                "best_valid_f1": best_valid_f1,
            },
            BEST_MODEL_PATH
        )

        best_marker = " ⭐ BEST"

    else:

        best_marker = ""

    epoch_time = (
        time.time()
        - epoch_start
    )

    print(
        f"Epoch [{epoch + 1:02d}/{NUM_EPOCHS}] "
        f"| "
        f"Train Loss: {train_loss:.4f} "
        f"| Valid Loss: {valid_loss:.4f} "
        f"| Train F1: {train_f1:.4f} "
        f"| Valid F1: {valid_f1:.4f} "
        f"| Time: {epoch_time:.1f}s"
        f"{best_marker}"
    )


total_training_time = (
    time.time()
    - training_start
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

HISTORY_PATH = (
    MODEL_DIRECTORY
    / "training_history.pt"
)

torch.save(
    history,
    HISTORY_PATH
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print(
    f"Total training time: "
    f"{total_training_time:.1f} seconds"
)

print(
    f"Best validation F1: "
    f"{best_valid_f1:.4f}"
)

print(
    f"\nBest model saved to:"
)

print(
    BEST_MODEL_PATH
)

print(
    f"\nTraining history saved to:"
)

print(
    HISTORY_PATH
)