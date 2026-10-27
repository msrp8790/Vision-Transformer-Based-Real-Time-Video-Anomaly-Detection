import sys
from pathlib import Path

# Add the VTAD project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.video_loader import load_video
from utils.video_loader import get_video_info
from utils.video_loader import release_video


ANOMALY_VIDEO = Path(
    r"C:\Users\thanu\OneDrive\Desktop\VTAD\dataset\train\anomaly\Abuse001_x264.mp4"
)

NORMAL_VIDEO = Path(
    r"C:\Users\thanu\OneDrive\Desktop\VTAD\dataset\train\normal\Normal_Videos_003_x264.mp4"
)


for video_path in [ANOMALY_VIDEO, NORMAL_VIDEO]:

    print("\n==============================")
    print("Video:", video_path.name)
    print("==============================")

    video = load_video(video_path)

    info = get_video_info(video)

    print("FPS        :", info["fps"])
    print("Frames     :", info["frame_count"])
    print(
        "Resolution :",
        f'{info["width"]} x {info["height"]}'
    )
    print(
        "Duration   :",
        f'{info["duration"]:.2f} seconds'
    )

    release_video(video)

    print("Video released successfully.")