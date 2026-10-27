import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from utils.feature_dataset import VideoFeatureDataset


FEATURE_DIRECTORY = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "train"
)


dataset = VideoFeatureDataset(
    FEATURE_DIRECTORY
)


print("========================================")
print("FEATURE DATASET TEST")
print("========================================")

print("Number of videos:", len(dataset))


features, label = dataset[0]

print("\nFirst sample:")
print("Feature shape:", features.shape)
print("Label:", label.item())


# Test DataLoader
loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)


batch_features, batch_labels = next(
    iter(loader)
)


print("\nDataLoader batch:")
print("Features shape:", batch_features.shape)
print("Labels shape:", batch_labels.shape)
print("Labels:", batch_labels)


print("\nFeature dataset test completed!")