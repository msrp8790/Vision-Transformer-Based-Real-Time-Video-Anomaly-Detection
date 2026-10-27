import sys
import time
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
# MODELS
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
# PREPROCESSING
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

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(
            checkpoint
        )

    model.to(DEVICE)
    model.eval()

    print("GRU model loaded successfully.")

    return model


# ============================================================
# EXTRACT FRAME FEATURE
# ============================================================

def extract_frame_feature(
    vit_model,
    frame,
):

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB,
    )

    image = Image.fromarray(
        frame_rgb
    )

    image_tensor = transform(
        image
    )

    feature = extract_features(
        vit_model,
        image_tensor,
    )

    return feature.squeeze(0)


# ============================================================
# PREDICT 16-FRAME SEQUENCE
# ============================================================

def predict_sequence(
    gru_model,
    features,
):

    # [16, 768]
    feature_tensor = torch.stack(
        features
    )

    # [1, 16, 768]
    model_input = (
        feature_tensor
        .unsqueeze(0)
        .to(DEVICE)
    )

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

    if (
        anomaly_probability
        >= ANOMALY_THRESHOLD
    ):
        label = "ANOMALY"
    else:
        label = "NORMAL"

    return (
        label,
        normal_probability,
        anomaly_probability,
    )


# ============================================================
# SINGLE DETECTION SESSION
# ============================================================

def run_detection(
    vit_model,
    gru_model,
):

    print("\n" + "=" * 70)
    print("STARTING NEW DETECTION SESSION")
    print("=" * 70)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print(
            "ERROR: Could not open webcam."
        )

        return None

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480,
    )

    features = []

    print(
        f"\nCollecting exactly {NUM_FRAMES} frames..."
    )

    while len(features) < NUM_FRAMES:

        success, frame = camera.read()

        if not success:

            print(
                "ERROR: Could not read webcam frame."
            )

            camera.release()
            cv2.destroyAllWindows()

            return None

        # ----------------------------------------------------
        # Display camera
        # ----------------------------------------------------

        display = frame.copy()

        text = (
            f"Collecting frames: "
            f"{len(features)}/{NUM_FRAMES}"
        )

        cv2.putText(
            display,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(
            "VTAD - Detection",
            display,
        )

        # ----------------------------------------------------
        # Extract feature
        # ----------------------------------------------------

        feature = extract_frame_feature(
            vit_model,
            frame,
        )

        features.append(
            feature
        )

        # ----------------------------------------------------
        # Allow Q to cancel
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            print(
                "\nDetection cancelled."
            )

            camera.release()
            cv2.destroyAllWindows()

            return None

    # ========================================================
    # EXACTLY 16 FRAMES HAVE BEEN COLLECTED
    # ========================================================

    print(
        "\n16 frames collected."
    )

    print(
        "Running GRU prediction..."
    )

    start_time = time.time()

    (
        label,
        normal_probability,
        anomaly_probability,
    ) = predict_sequence(
        gru_model,
        features,
    )

    inference_time = (
        time.time()
        - start_time
    )

    # ========================================================
    # CLOSE CAMERA IMMEDIATELY
    # ========================================================

    camera.release()
    cv2.destroyAllWindows()

    # ========================================================
    # RESULT
    # ========================================================

    print("\n" + "=" * 70)
    print("DETECTION RESULT")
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
        f"Prediction          : "
        f"{label}"
    )

    print(
        f"Inference time      : "
        f"{inference_time:.2f}s"
    )

    print("=" * 70)

    return {
        "label": label,
        "normal_probability": normal_probability,
        "anomaly_probability": anomaly_probability,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("VTAD - SINGLE SESSION WEBCAM DETECTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load models ONCE
    # --------------------------------------------------------

    print("\nLoading Vision Transformer...")

    vit_model = load_vit_model()

    print(
        "ViT loaded successfully."
    )

    gru_model = load_gru_model()

    # --------------------------------------------------------
    # Run ONE detection session
    # --------------------------------------------------------

    run_detection(
        vit_model,
        gru_model,
    )

    print(
        "\nCamera closed automatically."
    )

    print(
        "Run the program again to start a new session."
    )


if __name__ == "__main__":
    main()