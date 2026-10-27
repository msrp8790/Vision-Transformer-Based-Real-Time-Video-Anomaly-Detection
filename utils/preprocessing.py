from pathlib import Path

from PIL import Image
from torchvision import transforms


# Image size expected by ViT-Base
IMAGE_SIZE = 224


# ImageNet normalization values
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


# Preprocessing pipeline
preprocess = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGE_MEAN,
            std=IMAGE_STD
        ),
    ]
)


def preprocess_frame(frame_path):
    """
    Load and preprocess one video frame.

    Args:
        frame_path (str or Path): Path to the image frame.

    Returns:
        torch.Tensor: Preprocessed image tensor.
    """

    frame_path = Path(frame_path)

    image = Image.open(frame_path).convert("RGB")

    processed_image = preprocess(image)

    return processed_image