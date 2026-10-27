import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.frame_extractor import extract_frames

PROJECT_ROOT = Path(
    r"C:\Users\thanu\OneDrive\Desktop\VTAD"
)

ANOMALY_VIDEO = (
    PROJECT_ROOT
    / "dataset"
    / "train"
    / "anomaly"
    / "Abuse001_x264.mp4"
)

NORMAL_VIDEO = (
    PROJECT_ROOT
    / "dataset"
    / "train"
    / "normal"
    / "Normal_Videos_003_x264.mp4"
)


ANOMALY_OUTPUT = (
    PROJECT_ROOT
    / "frames"
    / "anomaly"
    / "Abuse001_x264"
)

NORMAL_OUTPUT = (
    PROJECT_ROOT
    / "frames"
    / "normal"
    / "Normal_Videos_003_x264"
)


anomaly_count = extract_frames(
    ANOMALY_VIDEO,
    ANOMALY_OUTPUT
)

normal_count = extract_frames(
    NORMAL_VIDEO,
    NORMAL_OUTPUT
)


print(
    f"Anomaly frames extracted: {anomaly_count}"
)

print(
    f"Normal frames extracted: {normal_count}"
)