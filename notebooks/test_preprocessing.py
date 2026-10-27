import sys
from pathlib import Path

# Add VTAD project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessing import preprocess_frame


FRAME_PATH = (
    PROJECT_ROOT
    / "frames"
    / "anomaly"
    / "Abuse001_x264"
    / "frame_0001.jpg"
)


processed_frame = preprocess_frame(FRAME_PATH)


print("Original image:", FRAME_PATH.name)
print("Processed shape:", processed_frame.shape)
print("Data type:", processed_frame.dtype)
print("Minimum value:", processed_frame.min().item())
print("Maximum value:", processed_frame.max().item())