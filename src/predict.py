
from pathlib import Path
import argparse

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR
    / "outputs"
    / "models"
    / "best_efficientnet_b0.pth"
)

IMAGE_SIZE = 224
MAX_IMAGE_SIDE = 2048

CLASS_NAMES = {
    0: "REAL",
    1: "AI-GENERATED",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================================
# IMAGE PREPROCESSING
# Must match validation/evaluation preprocessing
# ==========================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

image_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    ),
])


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    required_keys = [
        "model_state_dict",
        "class_to_idx",
        "image_size",
        "mean",
        "std",
    ]

    for key in required_keys:
        if key not in checkpoint:
            raise KeyError(
                f"Checkpoint is missing required key: {key}"
            )

    expected_mapping = {
        "real": 0,
        "fake": 1,
    }

    if checkpoint["class_to_idx"] != expected_mapping:
        raise ValueError(
            "Checkpoint class mapping does not match "
            "the expected mapping."
        )

    if checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError(
            "Checkpoint image size does not match "
            "prediction configuration."
        )

    if checkpoint["mean"] != IMAGENET_MEAN:
        raise ValueError("Image normalization mean mismatch.")

    if checkpoint["std"] != IMAGENET_STD:
        raise ValueError("Image normalization std mismatch.")

    model = models.efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(input_features, 2)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    return model


# ==========================================================
# PREPARE INPUT IMAGE
# ==========================================================

def prepare_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:

        # Reduce very large images before preprocessing.
        image.thumbnail(
            (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
            Image.Resampling.LANCZOS
        )

        # Handle transparent images consistently.
        if (
            image.mode in ("RGBA", "LA")
            or (
                image.mode == "P"
                and "transparency" in image.info
            )
        ):
            rgba_image = image.convert("RGBA")

            background = Image.new(
                "RGBA",
                rgba_image.size,
                (255, 255, 255, 255)
            )

            image = Image.alpha_composite(
                background,
                rgba_image
            ).convert("RGB")

        else:
            image = image.convert("RGB")

        tensor = image_transform(image)

    return tensor.unsqueeze(0)


# ==========================================================
# PREDICT SINGLE IMAGE
# ==========================================================

def predict_image(model, image_path):

    image_tensor = prepare_image(image_path)
    image_tensor = image_tensor.to(DEVICE)

    with torch.inference_mode():

        logits = model(image_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

    real_probability = probabilities[0].item() * 100
    ai_probability = probabilities[1].item() * 100

    prediction = CLASS_NAMES[predicted_index]

    return {
        "prediction": prediction,
        "real_probability": real_probability,
        "ai_probability": ai_probability,
    }


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Real vs AI Image Detector"
    )

    parser.add_argument(
        "image",
        help="Path of the image to classify"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("REAL VS AI IMAGE DETECTOR")
    print("=" * 60)

    model = load_model()

    print("\nAnalyzing image...")

    result = predict_image(
        model,
        args.image
    )

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)

    print("Image:", Path(args.image).name)
    print("Prediction:", result["prediction"])

    print(
        f"REAL probability: "
        f"{result['real_probability']:.2f}%"
    )

    print(
        f"AI-GENERATED probability: "
        f"{result['ai_probability']:.2f}%"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
