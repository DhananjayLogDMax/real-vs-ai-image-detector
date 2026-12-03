
from pathlib import Path
import csv
import random
from collections import Counter

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
RESULTS_DIR = PROJECT_DIR / "results"

OUTPUT_FILE = RESULTS_DIR / "train_val_split.csv"

VALIDATION_RATIO = 0.10
RANDOM_SEED = 42

CLASSES = {
    "real": 0,
    "fake": 1,
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".gif", ".mpo", ".tif", ".tiff"
}


# --------------------------------------------------
# GET IMAGE FILES
# --------------------------------------------------

def get_images(folder):
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    return sorted(
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    )


# --------------------------------------------------
# CREATE STRATIFIED TRAIN / VALIDATION SPLIT
# --------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    random_generator = random.Random(RANDOM_SEED)

    rows = []
    split_counts = Counter()

    for class_name, label in CLASSES.items():

        folder = DATASET_DIR / "train" / class_name
        images = get_images(folder)

        if not images:
            raise RuntimeError(f"No images found in {folder}")

        random_generator.shuffle(images)

        validation_count = max(
            1,
            int(len(images) * VALIDATION_RATIO)
        )

        validation_images = images[:validation_count]
        training_images = images[validation_count:]

        for image_path in training_images:
            rows.append({
                "filepath": image_path.relative_to(
                    DATASET_DIR
                ).as_posix(),
                "class_name": class_name,
                "label": label,
                "split": "train",
            })

        for image_path in validation_images:
            rows.append({
                "filepath": image_path.relative_to(
                    DATASET_DIR
                ).as_posix(),
                "class_name": class_name,
                "label": label,
                "split": "validation",
            })

        split_counts[(class_name, "train")] = len(training_images)
        split_counts[(class_name, "validation")] = len(validation_images)

    # Keep CSV order reproducible
    rows.sort(key=lambda row: (row["split"], row["filepath"]))

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "filepath",
                "class_name",
                "label",
                "split",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("=" * 60)
    print("TRAIN / VALIDATION SPLIT CREATED")
    print("=" * 60)

    for class_name in CLASSES:
        print(f"\nClass: {class_name}")
        print(
            "Train      :",
            split_counts[(class_name, "train")]
        )
        print(
            "Validation :",
            split_counts[(class_name, "validation")]
        )

    train_total = sum(
        count for (class_name, split), count
        in split_counts.items()
        if split == "train"
    )

    validation_total = sum(
        count for (class_name, split), count
        in split_counts.items()
        if split == "validation"
    )

    print("\nTotal training images     :", train_total)
    print("Total validation images   :", validation_total)
    print("Total manifest rows       :", len(rows))

    print("\nManifest saved to:")
    print(OUTPUT_FILE)

    print("\nOriginal dataset images were not moved or deleted.")
    print("The dataset/test folder was not used.")
    print("=" * 60)


if __name__ == "__main__":
    main()
