import sys
import time
import threading
from collections import deque
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from utils.preprocessing import preprocess
from models.vit_model import load_vit_model
from models.temporal_model import TemporalAnomalyModel


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

NUM_FRAMES = 16

THRESHOLD = 0.65

FEATURE_SIZE = 768

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "best_gru_model.pth"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VTAD",
    page_icon="🎥",
    layout="wide",
)


# ============================================================
# ALERT SOUND
# ============================================================

# The project is currently run locally on Windows.
# winsound plays the alert directly through the laptop speakers,
# so the alert is not dependent on browser autoplay permissions.
try:
    import winsound
except ImportError:
    winsound = None


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_models():

    print("Loading Vision Transformer...")

    vit_model = load_vit_model()

    print("ViT loaded successfully.")

    print("Loading trained GRU model...")

    gru_model = TemporalAnomalyModel(
        input_size=FEATURE_SIZE,
        hidden_size=128,
        num_layers=1,
        num_classes=2,
        dropout=0.0,
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint[
            "model_state_dict"
        ]
    else:
        state_dict = checkpoint

    gru_model.load_state_dict(
        state_dict
    )

    gru_model.to(DEVICE)

    gru_model.eval()

    print("GRU model loaded successfully.")

    return vit_model, gru_model


# ============================================================
# LOAD MODELS
# ============================================================

with st.spinner(
    "Loading VTAD models..."
):

    vit_model, gru_model = load_models()


# ============================================================
# LIVE CAMERA SHARED STATE
# ============================================================

camera_lock = threading.Lock()

live_frames = deque(
    maxlen=NUM_FRAMES
)


# ============================================================
# LIVE RESULT
# ============================================================

live_result = {
    "label": "WAITING",
    "normal": 0.0,
    "anomaly": 0.0,
    "predictions": 0,
    "inference_time": 0.0,
}


# ============================================================
# ALERT SOUND
# ============================================================

def play_alert_sound():
    """
    Automatically play a short alarm through the local Windows
    laptop speakers when an anomaly is detected.
    """

    if winsound is None:
        print(
            "Alert sound unavailable: Windows winsound is not available."
        )
        return

    try:
        winsound.Beep(880, 250)
        winsound.Beep(880, 250)
        winsound.Beep(1047, 400)

    except Exception as error:
        print("Alert sound error:", error)


# ============================================================
# CAMERA CALLBACK
# ============================================================

def video_frame_callback(
    frame: av.VideoFrame,
):

    image = frame.to_ndarray(
        format="rgb24"
    )

    with camera_lock:

        live_frames.append(
            image.copy()
        )

    # Keep camera display smooth.
    # ML inference is performed outside
    # the WebRTC callback.

    return frame


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_video_features(
    frames,
):
    """
    Extract ViT-DINO features from all
    frames using one batched forward pass.
    """

    image_tensors = []

    for frame in frames:

        image = Image.fromarray(
            frame
        )

        image_tensor = preprocess(
            image
        )

        image_tensors.append(
            image_tensor
        )

    batch = torch.stack(
        image_tensors
    ).to(DEVICE)

    with torch.no_grad():

        features = vit_model(
            batch
        )

    return features.cpu()


# ============================================================
# PREDICTION
# ============================================================

def predict_features(
    features,
):

    input_tensor = (
        features
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        output = gru_model(
            input_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1,
        )[0]

    normal_probability = (
        probabilities[0].item()
    )

    anomaly_probability = (
        probabilities[1].item()
    )

    if (
        anomaly_probability
        >= THRESHOLD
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
# DISPLAY RESULT
# ============================================================

def show_result(
    label,
    normal_probability,
    anomaly_probability,
    predictions,
    inference_time,
):
    """
    Display the latest VTAD prediction using native Streamlit
    components. No raw HTML is used for the result.
    """

    if label == "ANOMALY":

        st.error(
            "🚨 ANOMALY DETECTED"
        )

        st.write(
            "Anomalous activity detected."
        )

        st.write(
            f"Anomaly Probability: "
            f"{anomaly_probability:.2%}"
        )

        st.warning(
            "🔊 ALERT SOUND ACTIVE"
        )

        play_alert_sound()

    elif label == "NORMAL":

        st.success(
            "🟢 NORMAL ACTIVITY"
        )

        st.write(
            "No anomalous activity detected."
        )

        st.write(
            f"Anomaly Probability: "
            f"{anomaly_probability:.2%}"
        )

        st.info(
            "🔇 No Alert"
        )

    else:

        st.info(
            "⏳ COLLECTING FRAMES..."
        )

        st.write(
            "Waiting for 16 frames for temporal analysis."
        )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Normal Probability",
            f"{normal_probability:.2%}",
        )

    with col2:
        st.metric(
            "Anomaly Probability",
            f"{anomaly_probability:.2%}",
        )

    with col3:
        st.metric(
            "Predictions",
            predictions,
        )

    with col4:
        if predictions > 0:
            st.metric(
                "Inference Time",
                f"{inference_time:.2f}s",
            )
        else:
            st.metric(
                "Threshold",
                f"{THRESHOLD:.2f}",
            )


# ============================================================
# HEADER
# ============================================================

st.title("🎥 VTAD")

st.caption(
    "Video Transformer Based Anomaly Detection "
    "using ViT-DINO + GRU"
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "Detection Configuration"
    )

    st.write(
        "**Frames per Sequence**"
    )

    st.write(
        NUM_FRAMES
    )

    st.write(
        "**Detection Threshold**"
    )

    st.write(
        THRESHOLD
    )

    st.write(
        "**Feature Size**"
    )

    st.write(
        FEATURE_SIZE
    )

    st.write(
        "**Device**"
    )

    st.code(
        "cpu"
    )

    st.divider()

    st.info(
        """
        ViT-DINO extracts a
        768-dimensional feature
        vector from each frame.

        The GRU analyzes the
        temporal sequence and
        predicts Normal or Anomaly.

        An anomaly probability
        of 0.65 or higher triggers
        the anomaly alert.
        """
    )


# ============================================================
# DETECTION MODE
# ============================================================

mode = st.radio(
    "Detection Mode",
    [
        "🎥 Live Camera",
        "📁 Upload Video",
    ],
    horizontal=True,
)


# ============================================================
# LIVE CAMERA
# ============================================================

if mode == "🎥 Live Camera":

    st.subheader(
        "🎥 Live Camera Detection"
    )

    st.write(
        "Start the camera below. "
        "The system continuously collects "
        "16-frame temporal sequences."
    )

    # --------------------------------------------------------
    # SESSION STATE
    # --------------------------------------------------------

    if (
        "live_session_id"
        not in st.session_state
    ):

        st.session_state[
            "live_session_id"
        ] = 0

    if (
        "live_started"
        not in st.session_state
    ):

        st.session_state[
            "live_started"
        ] = False

    if (
        "live_history"
        not in st.session_state
    ):

        st.session_state[
            "live_history"
        ] = []

    # --------------------------------------------------------
    # WEBRTC
    # --------------------------------------------------------

    ctx = webrtc_streamer(

        key=(
            "vtad-live-camera-"
            + str(
                st.session_state[
                    "live_session_id"
                ]
            )
        ),

        mode=WebRtcMode.SENDRECV,

        video_frame_callback=(
            video_frame_callback
        ),

        media_stream_constraints={
            "video": True,
            "audio": False,
        },

        async_processing=True,
    )

    # --------------------------------------------------------
    # CAMERA RUNNING
    # --------------------------------------------------------

    if ctx.state.playing:

        # ----------------------------------------------------
        # RESET ONLY ON NEW START
        # ----------------------------------------------------

        if not st.session_state[
            "live_started"
        ]:

            with camera_lock:

                live_frames.clear()

            live_result[
                "label"
            ] = "WAITING"

            live_result[
                "normal"
            ] = 0.0

            live_result[
                "anomaly"
            ] = 0.0

            live_result[
                "predictions"
            ] = 0

            live_result[
                "inference_time"
            ] = 0.0

            st.session_state[
                "live_history"
            ] = []

            st.session_state[
                "live_started"
            ] = True

        st.success(
            "🟢 Camera detection is active."
        )

        status_placeholder = (
            st.empty()
        )

        result_placeholder = (
            st.empty()
        )

        metrics_placeholder = (
            st.empty()
        )

        progress_placeholder = (
            st.empty()
        )

        history_placeholder = (
            st.empty()
        )

        # ----------------------------------------------------
        # CONTINUOUS LIVE LOOP
        # ----------------------------------------------------

        while ctx.state.playing:

            # ------------------------------------------------
            # READ FRAME COUNT
            # ------------------------------------------------

            with camera_lock:

                current_count = len(
                    live_frames
                )

            # ------------------------------------------------
            # COLLECTING
            # ------------------------------------------------

            if current_count < NUM_FRAMES:

                with status_placeholder:

                    st.info(
                        f"⏳ Collecting frames... "
                        f"{current_count}/"
                        f"{NUM_FRAMES}"
                    )

                progress_placeholder.progress(
                    current_count
                    / NUM_FRAMES
                )

                time.sleep(
                    0.05
                )

                continue

            # ------------------------------------------------
            # GET EXACTLY 16 FRAMES
            # ------------------------------------------------

            with camera_lock:

                frames = list(
                    live_frames
                )

                live_frames.clear()

            # ------------------------------------------------
            # STATUS
            # ------------------------------------------------

            with status_placeholder:

                st.info(
                    "🧠 Analyzing temporal sequence..."
                )

            progress_placeholder.progress(
                1.0
            )

            # ------------------------------------------------
            # MODEL INFERENCE
            # ------------------------------------------------

            start_time = time.time()

            try:

                features = (
                    extract_video_features(
                        frames
                    )
                )

                (
                    label,
                    normal_probability,
                    anomaly_probability,
                ) = predict_features(
                    features
                )

                inference_time = (
                    time.time()
                    - start_time
                )

                # --------------------------------------------
                # UPDATE RESULT
                # --------------------------------------------

                live_result[
                    "label"
                ] = label

                live_result[
                    "normal"
                ] = normal_probability

                live_result[
                    "anomaly"
                ] = anomaly_probability

                live_result[
                    "predictions"
                ] += 1

                live_result[
                    "inference_time"
                ] = inference_time

                prediction_number = (
                    live_result[
                        "predictions"
                    ]
                )

                # --------------------------------------------
                # HISTORY
                # --------------------------------------------

                st.session_state[
                    "live_history"
                ].append(
                    {
                        "Prediction":
                            prediction_number,

                        "Result":
                            (
                                "🔴 ANOMALY"
                                if label
                                == "ANOMALY"
                                else
                                "🟢 NORMAL"
                            ),

                        "Anomaly Probability":
                            (
                                f"{anomaly_probability:.2%}"
                            ),

                        "Inference Time":
                            (
                                f"{inference_time:.2f}s"
                            ),
                    }
                )

                # Keep latest 10
                st.session_state[
                    "live_history"
                ] = (
                    st.session_state[
                        "live_history"
                    ][-10:]
                )

                # --------------------------------------------
                # DISPLAY
                # --------------------------------------------

                with result_placeholder:

                    show_result(
                        label,
                        normal_probability,
                        anomaly_probability,
                        prediction_number,
                        inference_time,
                    )

                with status_placeholder:

                    if label == "ANOMALY":

                        st.error(
                            "🚨 ANOMALY DETECTED — "
                            "ALERT SOUND PLAYING"
                        )

                    else:

                        st.success(
                            "🟢 Normal activity detected."
                        )

                # --------------------------------------------
                # HISTORY
                # --------------------------------------------

                with history_placeholder:

                    st.subheader(
                        "📊 Detection History"
                    )

                    st.dataframe(
                        st.session_state[
                            "live_history"
                        ],
                        width="stretch",
                        hide_index=True,
                    )

            except Exception as error:

                with status_placeholder:

                    st.error(
                        "Live detection error: "
                        f"{error}"
                    )

                print(
                    "Live detection error:",
                    error,
                )

            # ------------------------------------------------
            # NEXT TEMPORAL WINDOW
            # ------------------------------------------------

            progress_placeholder.progress(
                0.0
            )

            time.sleep(
                0.05
            )

        # ----------------------------------------------------
        # CAMERA STOPPED
        # ----------------------------------------------------

        with camera_lock:

            live_frames.clear()

        st.session_state[
            "live_started"
        ] = False

        st.info(
            "Camera stopped. "
            "Press START again to begin "
            "a new detection session."
        )


# ============================================================
# UPLOAD VIDEO
# ============================================================

else:

    st.subheader(
        "📁 Upload Video for Analysis"
    )

    st.write(
        "Upload a video and the system will "
        "uniformly sample 16 frames and "
        "classify the temporal sequence."
    )

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=[
            "mp4",
            "avi",
            "mov",
            "mkv",
        ],
    )

    if uploaded_file is not None:

        # ----------------------------------------------------
        # VIDEO PREVIEW
        # ----------------------------------------------------

        st.video(
            uploaded_file
        )

        st.divider()

        analyze = st.button(
            "🔍 ANALYZE VIDEO",
            width="stretch",
        )

        if analyze:

            # ------------------------------------------------
            # SAVE TEMPORARY VIDEO
            # ------------------------------------------------

            temp_directory = (
                PROJECT_ROOT
                / "outputs"
                / "uploaded_videos"
            )

            temp_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            video_path = (
                temp_directory
                / uploaded_file.name
            )

            with open(
                video_path,
                "wb",
            ) as file:

                file.write(
                    uploaded_file.getbuffer()
                )

            # ------------------------------------------------
            # OPEN VIDEO
            # ------------------------------------------------

            capture = cv2.VideoCapture(
                str(video_path)
            )

            if not capture.isOpened():

                st.error(
                    "Unable to open uploaded video."
                )

                st.stop()

            total_frames = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_COUNT
                )
            )

            fps = capture.get(
                cv2.CAP_PROP_FPS
            )

            if total_frames <= 0:

                capture.release()

                st.error(
                    "Video contains no frames."
                )

                st.stop()

            # ------------------------------------------------
            # UNIFORM FRAME SAMPLING
            # ------------------------------------------------

            indices = np.linspace(
                0,
                total_frames - 1,
                NUM_FRAMES,
                dtype=int,
            )

            frames = []

            progress = st.progress(
                0.0,
                text="Reading video...",
            )

            for position, index in enumerate(
                indices
            ):

                capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    int(index),
                )

                success, frame = (
                    capture.read()
                )

                if not success:

                    continue

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                frames.append(
                    frame
                )

                progress.progress(
                    (position + 1)
                    / NUM_FRAMES,
                    text=(
                        f"Reading frame "
                        f"{position + 1}/"
                        f"{NUM_FRAMES}"
                    ),
                )

            capture.release()

            if len(frames) != NUM_FRAMES:

                st.error(
                    f"Could only extract "
                    f"{len(frames)} of "
                    f"{NUM_FRAMES} frames."
                )

                st.stop()

            # ------------------------------------------------
            # MODEL INFERENCE
            # ------------------------------------------------

            with st.spinner(
                "Extracting ViT-DINO features "
                "and running GRU prediction..."
            ):

                start_time = time.time()

                features = (
                    extract_video_features(
                        frames
                    )
                )

                (
                    label,
                    normal_probability,
                    anomaly_probability,
                ) = predict_features(
                    features
                )

                inference_time = (
                    time.time()
                    - start_time
                )

            # ------------------------------------------------
            # RESULT
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "Detection Result"
            )

            show_result(
                label,
                normal_probability,
                anomaly_probability,
                1,
                inference_time,
            )

            # Automatic local alarm for anomaly.
            if label == "ANOMALY":
                play_alert_sound()

            # ------------------------------------------------
            # VIDEO INFORMATION
            # ------------------------------------------------

            duration = (
                total_frames / fps
                if fps > 0
                else 0
            )

            st.divider()

            st.subheader(
                "Video Information"
            )

            c1, c2, c3, c4 = (
                st.columns(4)
            )

            with c1:

                st.metric(
                    "Total Frames",
                    total_frames,
                )

            with c2:

                st.metric(
                    "FPS",
                    f"{fps:.2f}",
                )

            with c3:

                st.metric(
                    "Duration",
                    f"{duration:.2f}s",
                )

            with c4:

                st.metric(
                    "Frames Analyzed",
                    NUM_FRAMES,
                )

            if label == "ANOMALY":

                st.error(
                    "🚨 Anomaly detected in "
                    "the uploaded video."
                )

            else:

                st.success(
                    "✅ Uploaded video classified "
                    "as normal."
                )

# python -m streamlit run .\app\streamlit_app.py
# .\venv\Scripts\Activate.ps1