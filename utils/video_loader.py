import cv2


def load_video(video_path):
    """
    Open a video using OpenCV.

    Args:
        video_path (str): Path to the video file.

    Returns:
        cv2.VideoCapture: OpenCV video object.

    Raises:
        FileNotFoundError: If the video cannot be opened.
    """

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        raise FileNotFoundError(
            f"Unable to open video: {video_path}"
        )

    return video


def get_video_info(video):
    """
    Get basic information about an opened video.

    Args:
        video: OpenCV VideoCapture object.

    Returns:
        dict: Video information.
    """

    fps = video.get(cv2.CAP_PROP_FPS)
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frame_count / fps if fps > 0 else 0

    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }


def release_video(video):
    """
    Release the video resource.

    Args:
        video: OpenCV VideoCapture object.
    """

    video.release()