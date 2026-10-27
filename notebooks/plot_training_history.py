from pathlib import Path

import torch
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

HISTORY_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "training_history.pt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


history = torch.load(
    HISTORY_PATH,
    weights_only=True
)

epochs = range(
    1,
    len(history["train_loss"]) + 1
)


# ============================================================
# LOSS CURVE
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    history["valid_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "loss_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# ACCURACY CURVE
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["train_accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    history["valid_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "accuracy_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# F1 CURVE
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["train_f1"],
    marker="o",
    label="Training F1")

plt.plot(
    epochs,
    history["valid_f1"],
    marker="o",
    label="Validation F1"
)

best_epoch = max(
    epochs,
    key=lambda epoch:
        history["valid_f1"][epoch - 1]
)

best_f1 = history[
    "valid_f1"
][best_epoch - 1]

plt.scatter(
    [best_epoch],
    [best_f1],
    s=80,
    label=f"Best Epoch ({best_epoch})"
)

plt.xlabel("Epoch")
plt.ylabel("F1 Score")
plt.title("Training and Validation F1 Score")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "f1_curve.png",
    dpi=300
)

plt.close()


print("=" * 60)
print("TRAINING FIGURES CREATED")
print("=" * 60)

print(
    OUTPUT_DIR / "loss_curve.png"
)

print(
    OUTPUT_DIR / "accuracy_curve.png"
)

print(
    OUTPUT_DIR / "f1_curve.png"
)