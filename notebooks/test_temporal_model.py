import sys
from pathlib import Path

import torch


# Add VTAD project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from models.temporal_model import TemporalAnomalyModel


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


# Load saved feature sequences
anomaly_features = torch.load(
    ANOMALY_FEATURES,
    weights_only=True
)

normal_features = torch.load(
    NORMAL_FEATURES,
    weights_only=True
)


print("Anomaly feature shape:")
print(anomaly_features.shape)

print("\nNormal feature shape:")
print(normal_features.shape)


# Add batch dimension
anomaly_input = anomaly_features.unsqueeze(0)
normal_input = normal_features.unsqueeze(0)


print("\nModel input shape:")
print(anomaly_input.shape)


# Create model
model = TemporalAnomalyModel()

model.eval()


# Test anomaly sequence
with torch.no_grad():

    anomaly_output = model(
        anomaly_input
    )


# Test normal sequence
with torch.no_grad():

    normal_output = model(
        normal_input
    )


print("\nAnomaly output shape:")
print(anomaly_output.shape)

print("Anomaly output:")
print(anomaly_output)


print("\nNormal output shape:")
print(normal_output.shape)

print("Normal output:")
print(normal_output)


print("\nGRU temporal model test completed!")