import sys
from pathlib import Path

import torch


# Add VTAD project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from utils.preprocessing import preprocess_frame
from models.vit_model import load_vit_model
from models.vit_model import extract_features

def extract_video_features(
    video_frames,
    model
):
    """
    Extract ViT features from a sequence of video frames.

    Args:
        video_frames (list[Path]):
            Paths to pre-extracted video frames.

        model:
            Pretrained ViT feature extractor.

    Returns:
        torch.Tensor:
            Feature matrix with shape
            [number_of_frames, 768].
    """

    features = []

    for frame_path in video_frames:

        # Preprocess frame
        image_tensor = preprocess_frame(frame_path)

        # Extract ViT feature
        feature = extract_features(
            model,
            image_tensor
        )

        # Remove batch dimension
        feature = feature.squeeze(0)

        features.append(feature.cpu())

    return torch.stack(features)


def get_frame_paths(
    frames_directory,
    max_frames=10
):
    """
    Get a fixed number of frame paths.

    Args:
        frames_directory (str or Path):
            Directory containing extracted frames.

        max_frames (int):
            Maximum number of frames to use.

    Returns:
        list[Path]: Selected frame paths.
    """

    frames_directory = Path(frames_directory)

    frame_paths = sorted(
        frames_directory.glob("*.jpg")
    )

    return frame_paths[:max_frames]


def save_features(
    features,
    output_path
):
    """
    Save extracted features to disk.

    Args:
        features (torch.Tensor):
            Feature matrix.

        output_path (str or Path):
            Destination file.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        features,
        output_path
    )


def extract_and_save_video_features(
    frames_directory,
    output_path,
    model,
    max_frames=10
):
    """
    Extract features from selected frames
    and save them to disk.
    """

    frame_paths = get_frame_paths(
        frames_directory,
        max_frames=max_frames
    )

    if not frame_paths:
        raise FileNotFoundError(
            f"No frames found in: {frames_directory}"
        )

    features = extract_video_features(
        frame_paths,
        model
    )

    save_features(
        features,
        output_path
    )

    return features


if __name__ == "__main__":

    print("Loading Vision Transformer...")

    model = load_vit_model()

    print("ViT loaded successfully.")

    project_root = PROJECT_ROOT
    # Anomaly video
    
    anomaly_frames = (
        project_root
        / "frames"
        / "anomaly"
        / "Abuse001_x264"
    )

    anomaly_output = (
        project_root
        / "dataset"
        / "processed"
        / "features"
        / "anomaly"
        / "Abuse001_x264.pt"
    )

    print("\nProcessing anomaly video...")

    anomaly_features = (
        extract_and_save_video_features(
            anomaly_frames,
            anomaly_output,
            model,
            max_frames=10
        )
    )

    print(
        "Anomaly feature shape:",
        anomaly_features.shape
    )

    # ---------------------------------------------
    # Normal video
    # ---------------------------------------------

    normal_frames = (
        project_root
        / "frames"
        / "normal"
        / "Normal_Videos_003_x264"
    )

    normal_output = (
        project_root
        / "dataset"
        / "processed"
        / "features"
        / "normal"
        / "Normal_Videos_003_x264.pt"
    )

    print("\nProcessing normal video...")

    normal_features = (
        extract_and_save_video_features(
            normal_frames,
            normal_output,
            model,
            max_frames=10
        )
    )

    print(
        "Normal feature shape:",
        normal_features.shape
    )

    print("\nFeature extraction test completed!")