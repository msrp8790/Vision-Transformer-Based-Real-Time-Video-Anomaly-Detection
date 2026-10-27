import sys
import time
from pathlib import Path

import cv2
import torch
from PIL import Image


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from utils.preprocessing import preprocess
from models.vit_model import load_vit_model, extract_features


# ============================================================
# CONFIGURATION
# ============================================================

# Change this to 8, 16, or 32 for experiments.
NUM_FRAMES = 16

# Start with "train" for our pilot.
# Later we will use:
# "train", "valid", "test"
SPLIT = "test"

# Number of videos to process.
# Use 5 for the pilot.
# Use None for the complete split.
MAX_VIDEOS_PER_CLASS = None


# ============================================================
# DIRECTORIES
# ============================================================

INPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / SPLIT
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features"
    / SPLIT
)


# ============================================================
# VIDEO FRAME SAMPLING
# ============================================================

def sample_video_frames(video_path, num_frames):
    """
    Uniformly sample frames from a video.

    Returns:
        list of RGB frames
    """

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if total_frames <= 0:
        capture.release()

        raise RuntimeError(
            f"Video contains no frames: {video_path}"
        )

    # If the video has fewer frames than requested,
    # sample all available frames.
    actual_num_frames = min(
        num_frames,
        total_frames
    )

    frame_indices = torch.linspace(
        0,
        total_frames - 1,
        steps=actual_num_frames
    ).long().tolist()

    frames = []

    for frame_index in frame_indices:

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = capture.read()

        if not success:
            continue

        # OpenCV uses BGR.
        # Convert to RGB for PIL / ViT.
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frames.append(frame)

    capture.release()

    if len(frames) != actual_num_frames:
        raise RuntimeError(
            f"Could not extract all requested "
            f"frames from {video_path.name}"
        )

    return frames


# ============================================================
# PROCESS ONE VIDEO
# ============================================================

def process_video(
    video_path,
    label,
    model
):

    output_directory = (
        OUTPUT_DIR / label
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_directory
        / f"{video_path.stem}.pt"
    )

    # Skip if already processed.
    if output_path.exists():

        print(
            f"[SKIP] {video_path.name} "
            f"(features already exist)"
        )

        return "skipped"

    start_time = time.time()

    frames = sample_video_frames(
        video_path,
        NUM_FRAMES
    )

    features = []

    for frame in frames:

        image = Image.fromarray(
            frame
        )

        image_tensor = preprocess(
            image
        )

        feature = extract_features(
            model,
            image_tensor
        )

        feature = (
            feature
            .squeeze(0)
            .cpu()
        )

        features.append(feature)

    feature_tensor = torch.stack(
        features
    )

    torch.save(
        feature_tensor,
        output_path
    )

    elapsed_time = (
        time.time() - start_time
    )

    print(
        f"[{label.upper():7}] "
        f"{video_path.name} → "
        f"{tuple(feature_tensor.shape)} "
        f"| {elapsed_time:.1f}s"
    )

    return "processed"


# ============================================================
# GET VIDEOS
# ============================================================

def get_videos(label):

    directory = (
        INPUT_DIR / label
    )

    videos = sorted(
        directory.glob("*.mp4")
    )

    if MAX_VIDEOS_PER_CLASS is not None:

        videos = videos[
            :MAX_VIDEOS_PER_CLASS
        ]

    return videos


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("VTAD FEATURE EXTRACTION")
    print("=" * 60)

    print(
        f"Split              : {SPLIT}"
    )

    print(
        f"Frames per video   : {NUM_FRAMES}"
    )

    print(
        f"Videos per class   : "
        f"{MAX_VIDEOS_PER_CLASS}"
    )

    normal_videos = get_videos(
        "normal"
    )

    anomaly_videos = get_videos(
        "anomaly"
    )

    print(
        f"Normal videos      : "
        f"{len(normal_videos)}"
    )

    print(
        f"Anomaly videos     : "
        f"{len(anomaly_videos)}"
    )

    print("\nLoading ViT...")

    model = load_vit_model()

    print("ViT loaded successfully.\n")

    total_start_time = time.time()

    processed_count = 0
    skipped_count = 0
    failed_count = 0

    failures = []

    # --------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------

    for video_path in normal_videos:

        try:

            result = process_video(
                video_path,
                "normal",
                model
            )

            if result == "processed":
                processed_count += 1

            elif result == "skipped":
                skipped_count += 1

        except Exception as error:

            failed_count += 1

            failures.append(
                (
                    video_path.name,
                    "normal",
                    str(error)
                )
            )

            print(
                f"[FAILED] "
                f"{video_path.name}"
            )

            print(
                f"Reason: {error}"
            )

    # --------------------------------------------------------
    # ANOMALY
    # --------------------------------------------------------

    for video_path in anomaly_videos:

        try:

            result = process_video(
                video_path,
                "anomaly",
                model
            )

            if result == "processed":
                processed_count += 1

            elif result == "skipped":
                skipped_count += 1

        except Exception as error:

            failed_count += 1

            failures.append(
                (
                    video_path.name,
                    "anomaly",
                    str(error)
                )
            )

            print(
                f"[FAILED] "
                f"{video_path.name}"
            )

            print(
                f"Reason: {error}"
            )

    total_time = (
        time.time()
        - total_start_time
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 60)

    print(
        f"Processed : {processed_count}"
    )

    print(
        f"Skipped   : {skipped_count}"
    )

    print(
        f"Failed    : {failed_count}"
    )

    print(
        f"Total time: "
        f"{total_time:.1f} seconds"
    )

    if failures:

        print("\nFailed videos:")

        for name, label, error in failures:

            print(
                f"- [{label}] {name}"
            )

            print(
                f"  {error}"
            )

    print(
        "\nFeature extraction completed."
    )


if __name__ == "__main__":
    main()