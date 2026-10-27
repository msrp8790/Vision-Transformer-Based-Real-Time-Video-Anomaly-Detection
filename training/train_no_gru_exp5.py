import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.feature_dataset import VideoFeatureDataset


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 8
MAX_EPOCHS = 10
LEARNING_RATE = 0.001

INPUT_SIZE = 768
NUM_CLASSES = 2

DROPOUT = 0.2

RANDOM_SEED = 42
PATIENCE = 2

DEVICE = torch.device("cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(RANDOM_SEED)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("EXPERIMENT 5 - NO-GRU ABLATION")
print("=" * 70)

print(f"Device        : {DEVICE}")
print(f"Batch size    : {BATCH_SIZE}")
print(f"Max epochs    : {MAX_EPOCHS}")
print(f"Learning rate : {LEARNING_RATE}")
print(f"Dropout       : {DROPOUT}")
print(f"Patience      : {PATIENCE}")
print(f"Random seed   : {RANDOM_SEED}")


# ============================================================
# PATHS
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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "experiment_5"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

BEST_MODEL_PATH = (
    OUTPUT_DIR
    / "best_no_gru_exp5.pth"
)

HISTORY_PATH = (
    OUTPUT_DIR
    / "training_history_exp5.pt"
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
    f"Training videos   : {len(train_dataset)}"
)

print(
    f"Validation videos : {len(valid_dataset)}"
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

normal_count = 100
anomaly_count = 560

total_count = (
    normal_count + anomaly_count
)

normal_weight = (
    total_count
    / (2 * normal_count)
)

anomaly_weight = (
    total_count
    / (2 * anomaly_count)
)

class_weights = torch.tensor(
    [
        normal_weight,
        anomaly_weight,
    ],
    dtype=torch.float32,
).to(DEVICE)

print("\nClass weights:")

print(
    f"Normal  : {normal_weight:.4f}"
)

print(
    f"Anomaly : {anomaly_weight:.4f}"
)


# ============================================================
# NO-GRU MODEL
# ============================================================

class NoGRUAnomalyModel(nn.Module):
    """
    Ablation model without GRU.

    Input:
        [batch_size, 16, 768]

    Temporal information is removed by
    averaging the 16 frame-level features.

    Result:
        [batch_size, 768]

    Then a classifier predicts:
        0 = Normal
        1 = Anomaly
    """

    def __init__(
        self,
        input_size=768,
        num_classes=2,
        dropout=0.2,
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(
                input_size,
                64,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(
                64,
                num_classes,
            ),
        )

    def forward(self, x):

        # x shape:
        # [batch, sequence, features]

        pooled_features = x.mean(
            dim=1
        )

        # pooled_features:
        # [batch, 768]

        return self.classifier(
            pooled_features
        )


# ============================================================
# MODEL
# ============================================================

model = NoGRUAnomalyModel(
    input_size=INPUT_SIZE,
    num_classes=NUM_CLASSES,
    dropout=DROPOUT,
)

model.to(DEVICE)

print("\nModel:")
print(model)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


# ============================================================
# HISTORY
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


# ============================================================
# TRAIN FUNCTION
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
            labels,
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * features.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1,
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )

    loss_value = (
        running_loss
        / len(train_dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    return (
        loss_value,
        accuracy,
        precision,
        recall,
        f1,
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
                labels,
            )

            running_loss += (
                loss.item()
                * features.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1,
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    loss_value = (
        running_loss
        / len(valid_dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0,
    )

    return (
        loss_value,
        accuracy,
        precision,
        recall,
        f1,
    )


# ============================================================
# TRAINING
# ============================================================

print("\nStarting Experiment 5...\n")

start_time = time.time()

best_valid_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0


for epoch in range(MAX_EPOCHS):

    epoch_start = time.time()

    (
        train_loss,
        train_accuracy,
        train_precision,
        train_recall,
        train_f1,
    ) = train_one_epoch()

    (
        valid_loss,
        valid_accuracy,
        valid_precision,
        valid_recall,
        valid_f1,
    ) = validate()


    # --------------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    improved = (
        valid_f1 > best_valid_f1
    )

    if improved:

        best_valid_f1 = valid_f1
        best_epoch = epoch + 1

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "input_size":
                    INPUT_SIZE,

                "num_classes":
                    NUM_CLASSES,

                "num_frames":
                    16,

                "dropout":
                    DROPOUT,

                "best_valid_f1":
                    best_valid_f1,

                "best_epoch":
                    best_epoch,
            },
            BEST_MODEL_PATH,
        )

        marker = " ⭐ BEST"

    else:

        epochs_without_improvement += 1

        marker = ""


    elapsed = (
        time.time()
        - epoch_start
    )


    print(
        f"Epoch [{epoch + 1:02d}/{MAX_EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Valid Loss: {valid_loss:.4f} "
        f"| Train F1: {train_f1:.4f} "
        f"| Valid F1: {valid_f1:.4f} "
        f"| Time: {elapsed:.1f}s"
        f"{marker}"
    )


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "\nEarly stopping triggered."
        )

        print(
            f"No validation F1 improvement "
            f"for {PATIENCE} epochs."
        )

        break


# ============================================================
# SAVE HISTORY
# ============================================================

torch.save(
    history,
    HISTORY_PATH,
)


# ============================================================
# SUMMARY
# ============================================================

total_time = (
    time.time()
    - start_time
)

print("\n" + "=" * 70)
print("EXPERIMENT 5 COMPLETED")
print("=" * 70)

print(
    f"Epochs completed : "
    f"{len(history['train_loss'])}"
)

print(
    f"Best epoch      : "
    f"{best_epoch}"
)

print(
    f"Best valid F1   : "
    f"{best_valid_f1:.4f}"
)

print(
    f"Training time   : "
    f"{total_time:.1f} seconds"
)

print("\nBest model:")
print(BEST_MODEL_PATH)

print("\nTraining history:")
print(HISTORY_PATH)

print("=" * 70)