import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT MODELS
# ============================================================

from models.vit_model import load_vit_model, extract_features
from models.temporal_model import TemporalAnomalyModel


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

NUM_FRAMES = 16
INPUT_SIZE = 224

ANOMALY_THRESHOLD = 0.65

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "best_gru_model.pth"
)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (INPUT_SIZE, INPUT_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406,
        ],
        std=[
            0.229,
            0.224,
            0.225,
        ],
    ),
])


# ============================================================
# LOAD GRU MODEL
# ============================================================

def load_gru_model():

    print("Loading trained GRU model...")

    model = TemporalAnomalyModel(
        input_size=768,
        hidden_size=128,
        num_layers=1,
        num_classes=2,
        dropout=0.2,
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    # Our training script saved the state dict
    # inside a dictionary.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    model = model.to(DEVICE)
    model.eval()

    print("GRU model loaded successfully.")

    return model


# ============================================================
# SAMPLE VIDEO FRAMES
# ============================================================

def sample_frames(video_path):

    print("\nReading video:")
    print(video_path)

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    print(
        f"Total frames : {total_frames}"
    )

    print(
        f"FPS          : {fps:.2f}"
    )

    if total_frames < NUM_FRAMES:

        cap.release()

        raise RuntimeError(
            f"Video contains only "
            f"{total_frames} frames. "
            f"Need at least {NUM_FRAMES}."
        )

    # Select 16 evenly distributed frames.
    indices = torch.linspace(
        0,
        total_frames - 1,
        NUM_FRAMES,
    ).long().tolist()

    frames = []

    for index in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            index,
        )

        success, frame = cap.read()

        if not success:

            cap.release()

            raise RuntimeError(
                f"Could not read frame "
                f"{index}."
            )

        # OpenCV:
        # BGR → RGB
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        image = Image.fromarray(
            frame
        )

        frames.append(image)

    cap.release()

    print(
        f"Sampled frames: {len(frames)}"
    )

    return frames


# ============================================================
# EXTRACT VIDEO FEATURES
# ============================================================

def extract_video_features(
    vit_model,
    frames,
):

    feature_sequence = []

    print("\nExtracting ViT features...")

    for i, image in enumerate(frames):

        image_tensor = transform(
            image
        )

        feature = extract_features(
            vit_model,
            image_tensor,
        )

        # Feature shape:
        # [1, 768]

        feature = feature.squeeze(
            0
        )

        feature_sequence.append(
            feature
        )

        print(
            f"Frame "
            f"{i + 1:02d}/{len(frames)} "
            f"→ {tuple(feature.shape)}"
        )

    features = torch.stack(
        feature_sequence
    )

    # Expected:
    # [16, 768]

    print(
        "\nVideo feature shape:"
    )

    print(
        features.shape
    )

    return features


# ============================================================
# PREDICT
# ============================================================

def predict(
    gru_model,
    features,
):

    # Add batch dimension:
    #
    # [16, 768]
    #     ↓
    # [1, 16, 768]

    model_input = features.unsqueeze(
        0
    ).to(DEVICE)

    with torch.no_grad():

        logits = gru_model(
            model_input
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    normal_probability = (
        probabilities[0, 0].item()
    )

    anomaly_probability = (
        probabilities[0, 1].item()
    )

    if anomaly_probability >= ANOMALY_THRESHOLD:

        label = "ANOMALY"

    else:

        label = "NORMAL"

    return (
        label,
        normal_probability,
        anomaly_probability,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("VTAD VIDEO ANOMALY DETECTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Ask user for video
    # --------------------------------------------------------

    video_input = input(
        "\nEnter video path: "
    ).strip().strip('"')

    video_path = Path(
        video_input
    )

    if not video_path.is_absolute():

        video_path = (
            PROJECT_ROOT
            / video_path
        )

    if not video_path.exists():

        print(
            f"\nERROR: Video not found:"
        )

        print(video_path)

        return

    # --------------------------------------------------------
    # Load ViT
    # --------------------------------------------------------

    print(
        "\nLoading Vision Transformer..."
    )

    vit_model = load_vit_model()

    print(
        "ViT loaded successfully."
    )

    # --------------------------------------------------------
    # Load GRU
    # --------------------------------------------------------

    gru_model = load_gru_model()

    # --------------------------------------------------------
    # Sample frames
    # --------------------------------------------------------

    frames = sample_frames(
        video_path
    )

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    features = extract_video_features(
        vit_model,
        frames,
    )

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    (
        label,
        normal_probability,
        anomaly_probability,
    ) = predict(
        gru_model,
        features,
    )

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PREDICTION RESULT")
    print("=" * 70)

    print(
        f"Normal probability  : "
        f"{normal_probability:.4f}"
    )

    print(
        f"Anomaly probability : "
        f"{anomaly_probability:.4f}"
    )

    print(
        f"Threshold           : "
        f"{ANOMALY_THRESHOLD:.2f}"
    )

    print(
        f"\nPrediction          : "
        f"{label}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()