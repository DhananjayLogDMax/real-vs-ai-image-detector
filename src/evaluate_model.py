
from pathlib import Path
import csv
import json

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ==========================================================
# PATHS AND CONFIGURATION
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT_DIR / "dataset" / "test"
MODEL_PATH = ROOT_DIR / "outputs" / "models" / "best_efficientnet_b0.pth"
OUTPUT_DIR = ROOT_DIR / "outputs" / "evaluation"

IMAGE_SIZE = 224
MAX_IMAGE_SIDE = 2048
BATCH_SIZE = 32
NUM_WORKERS = 0

CLASS_TO_IDX = {
    "real": 0,
    "fake": 1
}

IDX_TO_CLASS = {
    0: "Real",
    1: "AI-generated"
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================================
# IMAGE PREPROCESSING
# Same validation preprocessing as training
# ==========================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


# ==========================================================
# TEST DATASET
# ==========================================================

class TestDataset(Dataset):

    def __init__(self, test_dir, transform=None):

        self.transform = transform
        self.samples = []

        for category, label in CLASS_TO_IDX.items():

            folder = test_dir / category

            if not folder.exists():
                raise FileNotFoundError(
                    f"Test folder not found: {folder}"
                )

            image_paths = sorted(
                path for path in folder.rglob("*")
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )

            for image_path in image_paths:
                self.samples.append((image_path, label))

        if not self.samples:
            raise RuntimeError("No test images found.")

        print("\nTest images discovered:")

        for category, label in CLASS_TO_IDX.items():

            count = sum(
                1 for _, sample_label in self.samples
                if sample_label == label
            )

            print(f"{category}: {count}")

        print("Total:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        try:
            with Image.open(image_path) as image:

                image.thumbnail(
                    (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
                    Image.Resampling.LANCZOS
                )

                # Match training: composite transparency onto white.
                if image.mode in ("RGBA", "LA") or (
                    image.mode == "P"
                    and "transparency" in image.info
                ):

                    rgba = image.convert("RGBA")

                    rgb_image = Image.new(
                        "RGB",
                        rgba.size,
                        (255, 255, 255)
                    )

                    rgb_image.paste(
                        rgba,
                        mask=rgba.getchannel("A")
                    )

                    image = rgb_image

                else:
                    image = image.convert("RGB")

                image = image.copy()

            if self.transform:
                image = self.transform(image)

            return image, label, str(image_path), None

        except Exception as error:

            error_message = (
                f"{type(error).__name__}: {error}"
            )

            return None, label, str(image_path), error_message


def collate_test_batch(batch):

    valid_images = []
    valid_labels = []
    valid_paths = []
    skipped_images = []

    for image, label, path, error in batch:

        if error is None:

            valid_images.append(image)
            valid_labels.append(label)
            valid_paths.append(path)

        else:

            skipped_images.append({
                "path": path,
                "error": error
            })

    if not valid_images:

        return None, None, [], skipped_images

    return (
        torch.stack(valid_images),
        torch.tensor(valid_labels, dtype=torch.long),
        valid_paths,
        skipped_images
    )


# ==========================================================
# LOAD BEST MODEL CHECKPOINT
# ==========================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Best model not found: {MODEL_PATH}"
        )

    print("\nLoading best model checkpoint...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Unexpected checkpoint format.")

    required_keys = {
        "model_state_dict",
        "class_to_idx",
        "image_size",
        "mean",
        "std",
        "epoch"
    }

    missing_keys = required_keys - set(checkpoint.keys())

    if missing_keys:
        raise ValueError(
            f"Checkpoint is missing keys: {sorted(missing_keys)}"
        )

    if checkpoint["class_to_idx"] != CLASS_TO_IDX:
        raise ValueError(
            "Checkpoint class mapping does not match test labels."
        )

    if checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError(
            "Checkpoint image size does not match evaluation settings."
        )

    if checkpoint["mean"] != IMAGENET_MEAN:
        raise ValueError("Normalization mean mismatch.")

    if checkpoint["std"] != IMAGENET_STD:
        raise ValueError("Normalization std mismatch.")

    # Recreate exactly the classifier used during training.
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
    print("Best checkpoint epoch:", checkpoint["epoch"])
    print(
        "Validation accuracy:",
        checkpoint.get("validation_accuracy")
    )
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    return model, checkpoint


# ==========================================================
# CONFUSION MATRIX PNG
# Uses PIL; no matplotlib dependency required.
# ==========================================================

def save_confusion_matrix_image(matrix, output_path):

    cell_size = 190
    left_margin = 145
    top_margin = 115
    right_margin = 35
    bottom_margin = 65

    width = left_margin + (2 * cell_size) + right_margin
    height = top_margin + (2 * cell_size) + bottom_margin

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    draw.text(
        (left_margin, 25),
        "Confusion Matrix",
        fill="black",
        font=font
    )

    draw.text(
        (left_margin + 25, 65),
        "Predicted",
        fill="black",
        font=font
    )

    draw.text(
        (10, 65),
        "Actual",
        fill="black",
        font=font
    )

    column_labels = ["Real", "AI-generated"]
    row_labels = ["Real", "AI-generated"]

    for column, label in enumerate(column_labels):

        x = left_margin + column * cell_size + 15

        draw.text(
            (x, top_margin - 25),
            label,
            fill="black",
            font=font
        )

    for row, label in enumerate(row_labels):

        y = top_margin + row * cell_size + 85

        draw.text(
            (15, y),
            label,
            fill="black",
            font=font
        )

    for row in range(2):

        for column in range(2):

            x1 = left_margin + column * cell_size
            y1 = top_margin + row * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size

            draw.rectangle(
                (x1, y1, x2, y2),
                fill="#E8EEF5",
                outline="black",
                width=2
            )

            value = int(matrix[row][column])
            text = str(value)

            draw.text(
                (x1 + cell_size // 2 - 10, y1 + cell_size // 2 - 8),
                text,
                fill="black",
                font=font
            )

    image.save(output_path)


# ==========================================================
# EVALUATION
# ==========================================================

def evaluate():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("REAL VS AI IMAGE DETECTOR")
    print("FINAL TEST SET EVALUATION")
    print("=" * 65)

    model, checkpoint = load_model()

    test_dataset = TestDataset(
        TEST_DIR,
        transform=test_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_test_batch
    )

    all_labels = []
    all_predictions = []
    all_ai_probabilities = []
    all_paths = []
    skipped_images = []

    print("\nStarting test evaluation...\n")

    with torch.inference_mode():

        for batch_number, (
            images,
            labels,
            paths,
            skipped
        ) in enumerate(test_loader, start=1):

            skipped_images.extend(skipped)

            if images is None:
                continue

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.cpu().tolist())

            all_ai_probabilities.extend(
                probabilities[:, 1].cpu().tolist()
            )

            all_paths.extend(paths)

            print(
                f"\rProcessed batches: "
                f"{batch_number}/{len(test_loader)}"
                f" | Evaluated images: {len(all_labels)}"
                f" | Skipped: {len(skipped_images)}",
                end="",
                flush=True
            )

    print("\n")

    if not all_labels:
        raise RuntimeError(
            "No valid test images could be evaluated."
        )

    y_true = all_labels
    y_pred = all_predictions
    y_prob = all_ai_probabilities

    # ======================================================
    # METRICS
    # ======================================================

    accuracy = accuracy_score(y_true, y_pred)

    confusion = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "AI-generated"],
        output_dict=True,
        zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Real", "AI-generated"],
        zero_division=0
    )

    roc_auc = None

    if len(set(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_prob)

    # Class-wise actual evaluated counts.
    actual_class_counts = {
        IDX_TO_CLASS[label]: y_true.count(label)
        for label in [0, 1]
    }

    predicted_class_counts = {
        IDX_TO_CLASS[label]: y_pred.count(label)
        for label in [0, 1]
    }

    # ======================================================
    # PRINT RESULTS
    # ======================================================

    print("=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print("Best checkpoint epoch:", checkpoint["epoch"])
    print("Images discovered:", len(test_dataset))
    print("Images evaluated:", len(y_true))
    print("Images skipped:", len(skipped_images))

    print("\nActual evaluated class counts:")
    for label, count in actual_class_counts.items():
        print(f"{label}: {count}")

    print("\nPredicted class counts:")
    for label, count in predicted_class_counts.items():
        print(f"{label}: {count}")

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    if roc_auc is not None:
        print(f"ROC-AUC: {roc_auc:.4f}")
    else:
        print("ROC-AUC: Not available (only one actual class present).")

    print("\nClass-wise and average metrics:")
    print(report_text)

    print("\nConfusion Matrix")
    print("Rows = Actual | Columns = Predicted")
    print("                    Pred Real  Pred AI")
    print(
        f"Actual Real         {confusion[0][0]:8d}"
        f"  {confusion[0][1]:7d}"
    )
    print(
        f"Actual AI           {confusion[1][0]:8d}"
        f"  {confusion[1][1]:7d}"
    )

    # ======================================================
    # SAVE METRICS
    # ======================================================

    metrics = {
        "model": "EfficientNet-B0",
        "best_checkpoint_epoch": int(checkpoint["epoch"]),
        "validation_accuracy": checkpoint.get("validation_accuracy"),
        "validation_loss": checkpoint.get("validation_loss"),
        "images_discovered": len(test_dataset),
        "images_evaluated": len(y_true),
        "images_skipped": len(skipped_images),
        "actual_class_counts": actual_class_counts,
        "predicted_class_counts": predicted_class_counts,
        "accuracy": float(accuracy),
        "roc_auc": (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),
        "classification_report": report_dict,
        "confusion_matrix": confusion.tolist(),
        "class_mapping": CLASS_TO_IDX
    }

    metrics_path = OUTPUT_DIR / "test_metrics.json"

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # ======================================================
    # SAVE HUMAN-READABLE REPORT
    # ======================================================

    report_path = OUTPUT_DIR / "classification_report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("REAL VS AI IMAGE DETECTOR\n")
        file.write("FINAL TEST SET EVALUATION\n")
        file.write("=" * 60 + "\n\n")

        file.write(
            f"Best checkpoint epoch: {checkpoint['epoch']}\n"
        )

        file.write(
            f"Images discovered: {len(test_dataset)}\n"
        )

        file.write(
            f"Images evaluated: {len(y_true)}\n"
        )

        file.write(
            f"Images skipped: {len(skipped_images)}\n\n"
        )

        file.write(
            f"Accuracy: {accuracy * 100:.2f}%\n"
        )

        if roc_auc is not None:
            file.write(f"ROC-AUC: {roc_auc:.4f}\n")

        file.write("\nClassification Report:\n")
        file.write(report_text)

        file.write("\nConfusion Matrix:\n")
        file.write(str(confusion))

        file.write("\n\nDetailed metrics:\n")
        file.write(json.dumps(metrics, indent=4))

    # ======================================================
    # SAVE PER-IMAGE PREDICTIONS
    # ======================================================

    predictions_path = OUTPUT_DIR / "test_predictions.csv"

    with open(
        predictions_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "actual_label",
            "predicted_label",
            "real_probability",
            "ai_probability"
        ])

        for path, actual, predicted, ai_probability in zip(
            all_paths,
            y_true,
            y_pred,
            y_prob
        ):

            writer.writerow([
                path,
                IDX_TO_CLASS[actual],
                IDX_TO_CLASS[predicted],
                1.0 - ai_probability,
                ai_probability
            ])

    # ======================================================
    # SAVE SKIPPED IMAGE DETAILS
    # ======================================================

    skipped_path = OUTPUT_DIR / "skipped_images.txt"

    with open(
        skipped_path,
        "w",
        encoding="utf-8"
    ) as file:

        if not skipped_images:
            file.write("No images were skipped.\n")

        for item in skipped_images:

            file.write(
                f"Image: {item['path']}\n"
                f"Error: {item['error']}\n\n"
            )

    # ======================================================
    # SAVE CONFUSION MATRIX IMAGE
    # ======================================================

    confusion_path = OUTPUT_DIR / "confusion_matrix.png"

    save_confusion_matrix_image(
        confusion,
        confusion_path
    )

    # ======================================================
    # FINAL OUTPUT
    # ======================================================

    print("\nEvaluation files saved:")

    print("Metrics JSON:", metrics_path)
    print("Classification report:", report_path)
    print("Predictions CSV:", predictions_path)
    print("Skipped image details:", skipped_path)
    print("Confusion matrix PNG:", confusion_path)

    print("\nTEST EVALUATION COMPLETE.")


if __name__ == "__main__":
    evaluate()
