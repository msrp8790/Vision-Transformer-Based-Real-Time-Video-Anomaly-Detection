import torch
import timm


DEVICE = torch.device("cpu")


def load_vit_model():
    """
    Load a pretrained Vision Transformer as a feature extractor.
    """

    model = timm.create_model(
        "vit_base_patch16_224.dino",
        pretrained=True,
        num_classes=0,
    )

    model = model.to(DEVICE)
    model.eval()

    # Freeze the model because we are using it
    # only as a feature extractor.
    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


def extract_features(model, image_tensor):
    """
    Extract a feature vector from one preprocessed image.
    """

    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():
        features = model(image_tensor)

    return features