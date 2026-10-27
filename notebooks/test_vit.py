import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessing import preprocess_frame
from models.vit_model import load_vit_model
from models.vit_model import extract_features


FRAME_PATH = (
    PROJECT_ROOT
    / "frames"
    / "anomaly"
    / "Abuse001_x264"
    / "frame_0001.jpg"
)


print("Loading Vision Transformer...")
print("Device: CPU")

model = load_vit_model()

print("Vision Transformer loaded successfully!")


image = preprocess_frame(FRAME_PATH)

print("\nProcessed image shape:")
print(image.shape)


print("\nExtracting features...")

features = extract_features(
    model,
    image
)


print("\nFeature extraction successful!")
print("Feature shape:", features.shape)
print("Data type:", features.dtype)
print("Device:", features.device)