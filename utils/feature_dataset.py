from pathlib import Path

import torch
from torch.utils.data import Dataset


class VideoFeatureDataset(Dataset):
    """
    Dataset for loading saved ViT feature sequences.

    Each .pt file contains:
        [sequence_length, feature_size]

    Example:
        [16, 768]

    Labels:
        0 -> Normal
        1 -> Anomaly
    """

    def __init__(self, feature_directory):
        self.feature_directory = Path(feature_directory)

        self.samples = []

        normal_directory = (
            self.feature_directory / "normal"
        )

        anomaly_directory = (
            self.feature_directory / "anomaly"
        )

        # Normal videos
        if normal_directory.exists():

            for feature_file in sorted(
                normal_directory.glob("*.pt")
            ):
                self.samples.append(
                    (feature_file, 0)
                )

        # Anomaly videos
        if anomaly_directory.exists():

            for feature_file in sorted(
                anomaly_directory.glob("*.pt")
            ):
                self.samples.append(
                    (feature_file, 1)
                )

        if not self.samples:
            raise ValueError(
                f"No feature files found in: "
                f"{self.feature_directory}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        feature_file, label = self.samples[index]

        features = torch.load(
            feature_file,
            weights_only=True
        )

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return features, label