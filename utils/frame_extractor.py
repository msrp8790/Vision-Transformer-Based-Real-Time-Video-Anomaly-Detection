from pathlib import Path

from utils.video_loader import load_video
from utils.video_loader import release_video


def extract_frames(
    video_path,
    output_dir,
    frame_interval=6
):
    """
    Extract frames from a video at a fixed interval.

    Args:
        video_path (str or Path): Path to the video.
        output_dir (str or Path): Folder where frames are saved.
        frame_interval (int): Save one frame every N frames.

    Returns:
        int: Number of frames extracted.
    """

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    video = load_video(video_path)

    frame_number = 0
    extracted_count = 0

    while True:

        success, frame = video.read()

        if not success:
            break

        if frame_number % frame_interval == 0:

            output_path = (
                output_dir
                / f"frame_{extracted_count + 1:04d}.jpg"
            )

            import cv2

            cv2.imwrite(
                str(output_path),
                frame
            )

            extracted_count += 1

        frame_number += 1

    release_video(video)

    return extracted_count