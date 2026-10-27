from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

HISTORY_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "training_history.pt"
)


history = torch.load(
    HISTORY_PATH,
    weights_only=True
)


print("=" * 90)
print("GRU TRAINING HISTORY")
print("=" * 90)

print(
    f"{'Epoch':>5} "
    f"{'Train Loss':>12} "
    f"{'Valid Loss':>12} "
    f"{'Train Acc':>12} "
    f"{'Valid Acc':>12} "
    f"{'Train F1':>12} "
    f"{'Valid F1':>12}"
)

print("-" * 90)

num_epochs = len(
    history["train_loss"]
)

for i in range(num_epochs):

    print(
        f"{i + 1:>5} "
        f"{history['train_loss'][i]:>12.4f} "
        f"{history['valid_loss'][i]:>12.4f} "
        f"{history['train_accuracy'][i]:>12.4f} "
        f"{history['valid_accuracy'][i]:>12.4f} "
        f"{history['train_f1'][i]:>12.4f} "
        f"{history['valid_f1'][i]:>12.4f}"
    )


best_epoch = (
    max(
        range(num_epochs),
        key=lambda i: history["valid_f1"][i]
    )
)

print("\n" + "=" * 90)

print(
    f"Best Epoch      : {best_epoch + 1}"
)

print(
    f"Best Valid F1   : "
    f"{history['valid_f1'][best_epoch]:.4f}"
)

print("=" * 90)