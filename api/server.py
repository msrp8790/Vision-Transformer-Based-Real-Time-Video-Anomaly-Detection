import base64
import sys
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT EXISTING MODELS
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
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="VTAD API",
    description="Real-time Video Temporal Anomaly Detection",
    version="1.0.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# LOAD MODELS ONCE
# ============================================================

print("=" * 70)
print("VTAD BACKEND")
print("=" * 70)

print("\nLoading Vision Transformer...")

vit_model = load_vit_model()

print("ViT loaded successfully.")


print("\nLoading trained GRU model...")

gru_model = TemporalAnomalyModel(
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
    gru_model.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    gru_model.load_state_dict(
        checkpoint
    )

gru_model = gru_model.to(DEVICE)
gru_model.eval()

print("GRU model loaded successfully.")

print("=" * 70)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def root():
    return {
        "status": "running",
        "project": "VTAD",
        "model": "ViT-DINO + GRU",
        "frames_per_sequence": NUM_FRAMES,
        "threshold": ANOMALY_THRESHOLD,
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "threshold": ANOMALY_THRESHOLD,
    }


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_frame_feature(frame):
    """
    Convert one OpenCV BGR frame into a 768-dimensional
    ViT-DINO feature vector.
    """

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
# GRU PREDICTION
# ============================================================

def predict_sequence(feature_buffer):
    """
    Predict anomaly probability from a 16-frame sequence.

    Input:
        deque/list containing 16 tensors of shape [768]

    Returns:
        label
        normal probability
        anomaly probability
    """

    features = torch.stack(
        list(feature_buffer)
    )

    # [16, 768] → [1, 16, 768]
    model_input = (
        features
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
# WEBSOCKET
# ============================================================

@app.websocket("/ws/detect")
async def detect(websocket: WebSocket):

    await websocket.accept()

    print("\nWebSocket detection session started.")

    # Fresh sequence for every new connection.
    feature_buffer = deque(
        maxlen=NUM_FRAMES
    )

    frame_count = 0
    prediction_count = 0

    try:

        while True:

            # ------------------------------------------------
            # Receive image from browser
            # ------------------------------------------------

            data = await websocket.receive_text()

            # Browser sends:
            #
            # data:image/jpeg;base64,/9j/...

            if "," in data:

                _, encoded = data.split(
                    ",",
                    1,
                )

            else:

                encoded = data

            # ------------------------------------------------
            # Decode image
            # ------------------------------------------------

            image_bytes = base64.b64decode(
                encoded
            )

            image_array = np.frombuffer(
                image_bytes,
                dtype=np.uint8,
            )

            frame = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR,
            )

            if frame is None:

                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid frame received.",
                })

                continue

            frame_count += 1

            # ------------------------------------------------
            # ViT feature
            # ------------------------------------------------

            feature = extract_frame_feature(
                frame
            )

            feature_buffer.append(
                feature
            )

            # ------------------------------------------------
            # Not enough frames yet
            # ------------------------------------------------

            if len(feature_buffer) < NUM_FRAMES:

                await websocket.send_json({
                    "type": "status",
                    "status": "COLLECTING",
                    "frames": len(feature_buffer),
                    "required_frames": NUM_FRAMES,
                })

                continue

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            (
                label,
                normal_probability,
                anomaly_probability,
            ) = predict_sequence(
                feature_buffer
            )

            prediction_count += 1

            # ------------------------------------------------
            # Send result
            # ------------------------------------------------

            await websocket.send_json({
                "type": "prediction",
                "label": label,
                "normal_probability": round(
                    normal_probability,
                    4,
                ),
                "anomaly_probability": round(
                    anomaly_probability,
                    4,
                ),
                "threshold": ANOMALY_THRESHOLD,
                "frames": frame_count,
                "prediction_number": prediction_count,
            })

    except WebSocketDisconnect:

        print(
            "WebSocket detection session ended."
        )

    except Exception as error:

        print(
            f"WebSocket error: {error}"
        )

        try:

            await websocket.send_json({
                "type": "error",
                "message": str(error),
            })

        except Exception:
            pass