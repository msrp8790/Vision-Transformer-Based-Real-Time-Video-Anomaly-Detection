import sys
import time
from pathlib import Path

import torch


# --------------------------------------------------
# Add VTAD project root to Python path
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from utils.video_loader import load_video, release_video
from utils.preprocessing import preprocess
from models.vit_model import load_vit_model, extract_features


# --------------------------------------------------
# Configuration
# --------------------------------------------------

FRAMES_PER_VIDEO = 16

NUM_NORMAL_VIDEOS = 5
NUM_ANOMALY_VIDEOS = 5


TRAIN_NORMAL_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "train"
    / "normal"
)

TRAIN_ANOMALY_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "train"
    / "anomaly"
)


FEATURE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / "train"
)


# --------------------------------------------------
# Select videos
# --------------------------------------------------

normal_videos = sorted(
    TRAIN_NORMAL_DIR.glob("*.mp4")
)[:NUM_NORMAL_VIDEOS]


anomaly_videos = sorted(
    TRAIN_ANOMALY_DIR.glob("*.mp4")
)[:NUM_ANOMALY_VIDEOS]


print("========================================")
print("PILOT FEATURE EXTRACTION")
print("========================================")

print(f"Normal videos  : {len(normal_videos)}")
print(f"Anomaly videos : {len(anomaly_videos)}")
print(f"Frames/video   : {FRAMES_PER_VIDEO}")


# --------------------------------------------------
# Extract evenly spaced frames
# --------------------------------------------------

def get_sampled_frames(video_path, number_of_frames):
    """
    Read a video and return evenly sampled frames.
    """

    video = load_video(video_path)

    total_frames = int(
        video.get(7)  # cv2.CAP_PROP_FRAME_COUNT
    )

    if total_frames == 0:
        release_video(video)
        raise ValueError(
            f"Video contains no frames: {video_path}"
        )

    indices = torch.linspace(
        0,
        total_frames - 1,
        steps=number_of_frames
    ).long().tolist()

    frames = []

    current_frame = 0
    target_index = 0

    while target_index < len(indices):

        success, frame = video.read()

        if not success:
            break

        if current_frame == indices[target_index]:

            frames.append(frame)
            target_index += 1

        current_frame += 1

    release_video(video)

    return frames


# --------------------------------------------------
# Process one video
# --------------------------------------------------

def process_video(
    video_path,
    label,
    model
):

    start_time = time.time()

    frames = get_sampled_frames(
        video_path,
        FRAMES_PER_VIDEO
    )

    if len(frames) != FRAMES_PER_VIDEO:
        raise RuntimeError(
            f"Expected {FRAMES_PER_VIDEO} frames "
            f"but received {len(frames)} "
            f"from {video_path.name}"
        )

    feature_list = []

    for frame in frames:

        # Convert OpenCV BGR frame to RGB
        frame = frame[:, :, ::-1].copy()

        # Convert numpy array to PIL image
        from PIL import Image

        image = Image.fromarray(frame)

        # Apply ViT preprocessing
        image_tensor = preprocess(image)

        # Extract ViT feature
        feature = extract_features(
            model,
            image_tensor
        )

        feature_list.append(
            feature.squeeze(0).cpu()
        )

    features = torch.stack(feature_list)

    output_dir = (
        FEATURE_OUTPUT_DIR
        / label
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / f"{video_path.stem}.pt"
    )

    torch.save(
        features,
        output_path
    )

    elapsed = time.time() - start_time

    print(
        f"[{label.upper():7}] "
        f"{video_path.name} → "
        f"{features.shape} | "
        f"{elapsed:.1f}s"
    )


# --------------------------------------------------
# Load ViT
# --------------------------------------------------

print("\nLoading Vision Transformer...")

model = load_vit_model()

print("ViT loaded successfully.\n")


# --------------------------------------------------
# Process normal videos
# --------------------------------------------------

for video_path in normal_videos:

    process_video(
        video_path,
        "normal",
        model
    )


# --------------------------------------------------
# Process anomaly videos
# --------------------------------------------------

for video_path in anomaly_videos:

    process_video(
        video_path,
        "anomaly",
        model
    )


print("\n========================================")
print("PILOT EXTRACTION COMPLETED")
print("========================================")