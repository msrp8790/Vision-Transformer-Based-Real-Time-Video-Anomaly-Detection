import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


ANOMALY_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "anomaly"
    / "Abuse001_x264.pt"
)

NORMAL_FEATURES = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "normal"
    / "Normal_Videos_003_x264.pt"
)


for feature_file in [
    ANOMALY_FEATURES,
    NORMAL_FEATURES
]:

    features = torch.load(
        feature_file,
        weights_only=True
    )

    print("\n==============================")
    print("File:", feature_file.name)
    print("Shape:", features.shape)
    print("Data type:", features.dtype)
    print("Min:", features.min().item())
    print("Max:", features.max().item())
    print("==============================")