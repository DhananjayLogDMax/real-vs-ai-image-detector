
from pathlib import Path
import csv
import os
import random
import time
import sys

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


# ==========================================================
# CONFIGURATION
# ==========================================================

SCRIPT_DIR = Path(__file__).resolve().parent


def find_project_dir():
    # Find the project root by its expected dataset + manifest structure.
    for candidate in (SCRIPT_DIR, *SCRIPT_DIR.parents):
        if (candidate / "dataset").is_dir() and (
            candidate / "results" / "train_val_split.csv"
        ).is_file():
            return candidate

    configured_root = os.environ.get("REAL_AI_PROJECT_DIR")
    if configured_root:
        candidate = Path(configured_root).expanduser().resolve()
        if (candidate / "dataset").is_dir() and (
            candidate / "results" / "train_val_split.csv"
        ).is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate the project root. Place this script inside the "
        "project's src folder, or set REAL_AI_PROJECT_DIR to the project "
        "root containing dataset/ and results/train_val_split.csv."
    )


PROJECT_DIR = find_project_dir()

DATASET_DIR = PROJECT_DIR / "dataset"
MANIFEST_FILE = PROJECT_DIR / "results" / "train_val_split.csv"

MODEL_DIR = PROJECT_DIR / "outputs" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_efficientnet_b0.pth"
LATEST_CHECKPOINT_PATH = MODEL_DIR / "latest_training_checkpoint.pth"

RESUME_TRAINING = True
CHECKPOINT_EVERY_BATCHES = 50

IMAGE_SIZE = 224
MAX_IMAGE_SIDE = 2048  # Downscale huge images before transforms
BATCH_SIZE = 64
EPOCHS = 5

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

NUM_WORKERS = 0
PRINT_EVERY_BATCHES = 10  # Print a fresh line every 10 batches
RANDOM_SEED = 42

CLASS_TO_IDX = {
    "real": 0,
    "fake": 1,
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ==========================================================
# REPRODUCIBILITY
# ==========================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ==========================================================
# DEVICE
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("REAL VS AI IMAGE DETECTOR")
print("EfficientNet-B0 Training")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================================
# IMAGE TRANSFORMS
# ==========================================================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.80, 1.0)
    ),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10,
        saturation=0.10,
        hue=0.02
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    ),
])


validation_transform = transforms.Compose([
    transforms.Resize(256),

    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    ),
])


# ==========================================================
# CUSTOM DATASET
# ==========================================================

class RealAIDataset(Dataset):

    def __init__(self, manifest_file, split, transform=None):

        self.transform = transform
        self.samples = []

        with open(
            manifest_file,
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                if row["split"] != split:
                    continue

                relative_path = Path(row["filepath"])
                image_path = DATASET_DIR / relative_path

                label = int(row["label"])

                self.samples.append(
                    (image_path, label)
                )

        if not self.samples:
            raise RuntimeError(
                f"No images found for split: {split}"
            )

        print(
            f"{split.capitalize()} samples:",
            len(self.samples)
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            # Keep PIL's default decompression-bomb protection enabled.
            # Downscale unusually large images to reduce memory/preprocessing cost.
            image.thumbnail(
                (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
                Image.Resampling.LANCZOS
            )

            # Composite transparent images onto white before RGB conversion.
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                rgba = image.convert("RGBA")
                rgb_image = Image.new("RGB", rgba.size, (255, 255, 255))
                rgb_image.paste(rgba, mask=rgba.getchannel("A"))
                image = rgb_image
            else:
                image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ==========================================================
# LOAD DATASETS
# ==========================================================

if not MANIFEST_FILE.exists():
    raise FileNotFoundError(
        f"Manifest not found: {MANIFEST_FILE}"
    )

train_dataset = RealAIDataset(
    MANIFEST_FILE,
    split="train",
    transform=train_transform
)

validation_dataset = RealAIDataset(
    MANIFEST_FILE,
    split="validation",
    transform=validation_transform
)


def make_train_loader(epoch, start_batch=0):
    """Rebuild deterministic epoch order and skip already completed batches."""
    order_generator = torch.Generator()
    order_generator.manual_seed(RANDOM_SEED + epoch)
    epoch_indices = torch.randperm(
        len(train_dataset), generator=order_generator
    ).tolist()

    # Separate DataLoader seed generator so creating a resumed iterator does not
    # consume the restored global RNG used by random image augmentations.
    loader_generator = torch.Generator()
    loader_generator.manual_seed(RANDOM_SEED + 100000 + epoch)
    start_sample = start_batch * BATCH_SIZE
    remaining_indices = epoch_indices[start_sample:]

    return DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=remaining_indices,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        generator=loader_generator
    )


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# ==========================================================
# LOAD PRETRAINED EFFICIENTNET-B0
# ==========================================================

print("\nLoading pretrained EfficientNet-B0...")

weights = models.EfficientNet_B0_Weights.DEFAULT

model = models.efficientnet_b0(
    weights=weights
)

# Replace the original classifier with 2 output classes
input_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(p=0.30),
    nn.Linear(input_features, 2)
)

model = model.to(DEVICE)

print("Model loaded successfully.")
print("Classes: Real = 0, AI-generated = 1")


# ==========================================================
# LOSS, OPTIMIZER AND SCHEDULER
# ==========================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# Mixed precision helps reduce GPU memory usage
scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)


# ==========================================================
# CHECKPOINT / RESUME UTILITIES
# ==========================================================

def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state()
    }
    if DEVICE.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if DEVICE.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def training_config():
    return {
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "max_image_side": MAX_IMAGE_SIDE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "random_seed": RANDOM_SEED,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "manifest_path": str(MANIFEST_FILE.resolve()),
        "manifest_size_bytes": MANIFEST_FILE.stat().st_size,
        "manifest_mtime_ns": MANIFEST_FILE.stat().st_mtime_ns,
        "class_to_idx": CLASS_TO_IDX,
        "model_name": "efficientnet_b0"
    }


def save_latest_checkpoint(
    epoch, stage, next_batch, running_loss=0.0,
    correct=0, total=0, train_loss=None, train_accuracy=None,
    validation_loss=None, validation_accuracy=None
):
    payload = {
        "checkpoint_version": 1,
        "stage": stage,
        "epoch": epoch,
        "next_batch": next_batch,
        "running_loss": running_loss,
        "correct": correct,
        "total": total,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "best_validation_loss": best_validation_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "rng_state": capture_rng_state(),
        "config": training_config()
    }
    temp_path = LATEST_CHECKPOINT_PATH.with_suffix('.tmp')
    torch.save(payload, temp_path)
    os.replace(temp_path, LATEST_CHECKPOINT_PATH)


def load_latest_checkpoint():
    global best_validation_loss
    if not RESUME_TRAINING or not LATEST_CHECKPOINT_PATH.exists():
        return None

    print("\nFound latest training checkpoint.")
    print("Loading checkpoint...")
    try:
        payload = torch.load(
            LATEST_CHECKPOINT_PATH, map_location="cpu", weights_only=False
        )
    except TypeError:
        payload = torch.load(LATEST_CHECKPOINT_PATH, map_location="cpu")

    if payload.get("checkpoint_version") != 1:
        raise RuntimeError(
            "Unsupported checkpoint version. Keep a backup of the checkpoint "
            "and do not delete it until you decide whether to restart."
        )

    if payload.get("stage") not in {
        "train", "validation", "post_validation", "done"
    }:
        raise RuntimeError(
            f"Invalid checkpoint stage: {payload.get('stage')!r}"
        )

    saved_config = payload.get("config", {})
    current_config = training_config()
    must_match = [
        "batch_size", "image_size", "max_image_side", "learning_rate",
        "weight_decay", "random_seed", "train_samples", "validation_samples",
        "manifest_path", "manifest_size_bytes", "manifest_mtime_ns",
        "class_to_idx", "model_name"
    ]
    mismatches = [
        key for key in must_match
        if saved_config.get(key) != current_config.get(key)
    ]
    if mismatches:
        raise RuntimeError(
            "Cannot safely resume: checkpoint settings differ for "
            + ', '.join(mismatches)
            + ". Keep these settings unchanged to resume safely."
        )

    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    scheduler.load_state_dict(payload["scheduler_state_dict"])
    scaler.load_state_dict(payload["scaler_state_dict"])
    best_validation_loss = payload.get("best_validation_loss", float('inf'))
    restore_rng_state(payload.get("rng_state"))

    print(
        f"Resume point: epoch={payload['epoch']}, stage={payload['stage']}, "
        f"completed batches={payload.get('next_batch', 0)}",
        flush=True
    )
    return payload


# ==========================================================
# LIVE BATCH PROGRESS
# ==========================================================

def show_batch_line(stage, epoch, batch_idx, total_batches, loss_value):
    """Print batch progress on a new terminal line at a readable interval."""
    if batch_idx % PRINT_EVERY_BATCHES != 0 and batch_idx != total_batches:
        return

    print(
        f"Epoch [{epoch}/{EPOCHS}], "
        f"{stage} Batch [{batch_idx}/{total_batches}], "
        f"Loss: {loss_value:.4f}",
        flush=True
    )


# ==========================================================
# TRAINING FUNCTION
# ==========================================================

def train_one_epoch(epoch, start_batch=0, saved_metrics=None):
    model.train()
    saved_metrics = saved_metrics or {}
    running_loss = float(saved_metrics.get("running_loss", 0.0))
    correct = int(saved_metrics.get("correct", 0))
    total = int(saved_metrics.get("total", 0))

    train_loader = make_train_loader(epoch, start_batch)
    total_batches = (len(train_dataset) + BATCH_SIZE - 1) // BATCH_SIZE
    display_start_batch = min(start_batch + 1, total_batches)
    print(
        f"\nEpoch [{epoch}/{EPOCHS}] training from batch "
        f"[{display_start_batch}/{total_batches}]",
        flush=True
    )

    # Write a starting checkpoint before processing the first batch of an epoch.
    if start_batch == 0:
        save_latest_checkpoint(
            epoch=epoch,
            stage="train",
            next_batch=0,
            running_loss=running_loss,
            correct=correct,
            total=total
        )

    for local_idx, (images, labels) in enumerate(train_loader, start=1):
        batch_idx = start_batch + local_idx
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda")
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        show_batch_line("Train", epoch, batch_idx, total_batches, loss.item())

        if batch_idx % CHECKPOINT_EVERY_BATCHES == 0 or batch_idx == total_batches:
            # Keep the stage as "train" until aggregate train metrics are computed.
            # The outer loop then writes the validation-stage checkpoint with metrics.
            save_latest_checkpoint(
                epoch=epoch,
                stage="train",
                next_batch=batch_idx,
                running_loss=running_loss,
                correct=correct,
                total=total
            )

    if total == 0:
        raise RuntimeError("No training batches were processed.")
    return running_loss / total, correct / total


# ==========================================================
# VALIDATION FUNCTION
# ==========================================================

def validate_one_epoch(epoch):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    total_batches = len(validation_loader)
    progress_start = time.time()

    with torch.no_grad():

        for batch_idx, (images, labels) in enumerate(validation_loader, start=1):

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            show_batch_line(
                "Val", epoch, batch_idx, total_batches, loss.item()
            )

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy

# ==========================================================
# TRAINING LOOP
# ==========================================================

best_validation_loss = float("inf")

print("\nStarting training...")
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Checkpoint every:", CHECKPOINT_EVERY_BATCHES, "batches")
print("Resume enabled:", RESUME_TRAINING)

resume_payload = load_latest_checkpoint()
if resume_payload is None:
    start_epoch = 1
    stage = "train"
    start_batch = 0
    saved_metrics = {}
    saved_train_loss = None
    saved_train_accuracy = None
    saved_validation_loss = None
    saved_validation_accuracy = None
    print("No checkpoint found. Starting from Epoch 1.")
else:
    start_epoch = int(resume_payload["epoch"])
    stage = resume_payload["stage"]
    start_batch = int(resume_payload.get("next_batch", 0))
    saved_metrics = {
        "running_loss": resume_payload.get("running_loss", 0.0),
        "correct": resume_payload.get("correct", 0),
        "total": resume_payload.get("total", 0)
    }
    saved_train_loss = resume_payload.get("train_loss")
    saved_train_accuracy = resume_payload.get("train_accuracy")
    saved_validation_loss = resume_payload.get("validation_loss")
    saved_validation_accuracy = resume_payload.get("validation_accuracy")

# If a completed checkpoint is reused with a larger EPOCHS value, continue
# from the next epoch instead of treating the old run as permanently finished.
if stage == "done" and start_epoch < EPOCHS:
    start_epoch += 1
    stage = "train"
    start_batch = 0
    saved_metrics = {}
    saved_train_loss = None
    saved_train_accuracy = None
    saved_validation_loss = None
    saved_validation_accuracy = None

if start_epoch > EPOCHS or stage == "done":
    print("Training was already completed according to the checkpoint.")
else:
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start_time = time.time()

        if stage == "post_validation":
            # Validation and scheduler update were already completed and saved.
            # Reuse those metrics instead of validating or stepping twice.
            train_loss = saved_train_loss
            train_accuracy = saved_train_accuracy
            validation_loss = saved_validation_loss
            validation_accuracy = saved_validation_accuracy
            current_lr = optimizer.param_groups[0]["lr"]
            elapsed_time = time.time() - epoch_start_time
            print(f"Resuming Epoch [{epoch}/{EPOCHS}] after validation.")
        else:
            if stage == "train":
                train_loss, train_accuracy = train_one_epoch(
                    epoch, start_batch=start_batch, saved_metrics=saved_metrics
                )
            else:
                train_loss = saved_train_loss
                train_accuracy = saved_train_accuracy
                print(f"Resuming Epoch [{epoch}/{EPOCHS}] at validation stage.")

            save_latest_checkpoint(
                epoch=epoch,
                stage="validation",
                next_batch=(len(train_dataset) + BATCH_SIZE - 1) // BATCH_SIZE,
                train_loss=train_loss,
                train_accuracy=train_accuracy
            )

            validation_loss, validation_accuracy = validate_one_epoch(epoch)
            scheduler.step(validation_loss)
            current_lr = optimizer.param_groups[0]["lr"]
            elapsed_time = time.time() - epoch_start_time

            # Save immediately after scheduler.step so a normal interruption
            # later in epoch-finalization won't cause a second scheduler step.
            save_latest_checkpoint(
                epoch=epoch,
                stage="post_validation",
                next_batch=(len(train_dataset) + BATCH_SIZE - 1) // BATCH_SIZE,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                validation_loss=validation_loss,
                validation_accuracy=validation_accuracy
            )

        print("\n" + "-" * 65)
        print(f"Epoch {epoch}/{EPOCHS}")
        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}%"
        )
        print(
            f"Validation Loss: {validation_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy * 100:.2f}%"
        )
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Epoch Time: {elapsed_time / 60:.2f} minutes")

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": CLASS_TO_IDX,
                "image_size": IMAGE_SIZE,
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
                "epoch": epoch,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy
            }
            torch.save(best_checkpoint, BEST_MODEL_PATH)
            print("Best model checkpoint saved!")

        if epoch == EPOCHS:
            next_stage = "done"
            next_epoch = epoch
        else:
            next_stage = "train"
            next_epoch = epoch + 1

        save_latest_checkpoint(
            epoch=next_epoch,
            stage=next_stage,
            next_batch=0,
            running_loss=0.0,
            correct=0,
            total=0
        )

        stage = "train"
        start_batch = 0
        saved_metrics = {}
        saved_train_loss = None
        saved_train_accuracy = None
        saved_validation_loss = None
        saved_validation_accuracy = None


# TRAINING COMPLETE
# ==========================================================

print("\n" + "=" * 65)
print("TRAINING COMPLETE")
print("=" * 65)

print("Best validation loss:", best_validation_loss)

print("Best model saved at:")
print(BEST_MODEL_PATH)
print("Latest resume checkpoint:")
print(LATEST_CHECKPOINT_PATH)

print("=" * 65)
