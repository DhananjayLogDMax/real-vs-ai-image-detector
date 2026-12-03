from pathlib import Path
from PIL import Image
from collections import Counter
import csv

# ============================================================
# DATASET PATH
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\LogDMax\Desktop\Real-AI-Image-Detector\dataset"
)

FOLDERS = [
    DATASET_DIR / "train" / "fake",
    DATASET_DIR / "train" / "real",
    DATASET_DIR / "test" / "fake",
    DATASET_DIR / "test" / "real",
]

EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".mpo"
}

# ============================================================
# RESULT FILE
# ============================================================

RESULT_DIR = Path(
    r"C:\Users\LogDMax\Desktop\Real-AI-Image-Detector\results"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FAILED_FILE = RESULT_DIR / "rgb_preprocess_failures.csv"


# ============================================================
# COUNTERS
# ============================================================

total = 0
successful = 0
failed = 0

mode_counter = Counter()

failure_records = []


# ============================================================
# START
# ============================================================

print("=" * 70)
print("RGB PREPROCESSING VALIDATION")
print("=" * 70)

print()
print("Dataset:", DATASET_DIR)

print()


# ============================================================
# SCAN DATASET
# ============================================================

for folder in FOLDERS:

    print("=" * 70)
    print("Checking:", folder)
    print("=" * 70)

    if not folder.exists():

        print("❌ Folder not found")
        continue

    folder_total = 0
    folder_success = 0
    folder_failed = 0

    for file in folder.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in EXTENSIONS:
            continue

        total += 1
        folder_total += 1

        try:

            with Image.open(file) as img:

                original_mode = img.mode

                mode_counter[original_mode] += 1

                # ------------------------------------------------
                # Convert image to RGB
                # ------------------------------------------------

                rgb_image = img.convert("RGB")

                # Force image data to be read
                rgb_image.load()

                successful += 1
                folder_success += 1

        except Exception as e:

            failed += 1
            folder_failed += 1

            failure_records.append([
                str(file),
                str(e)
            ])

    print()
    print("Images checked :", folder_total)
    print("RGB successful :", folder_success)
    print("Failed        :", folder_failed)

    print()


# ============================================================
# SAVE FAILURES
# ============================================================

with open(
    FAILED_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "file",
        "error"
    ])

    writer.writerows(
        failure_records
    )


# ============================================================
# FINAL RESULT
# ============================================================

print("=" * 70)
print("RGB PREPROCESSING RESULT")
print("=" * 70)

print()

print("Total images checked :", total)
print("RGB conversion OK    :", successful)
print("Conversion failed    :", failed)

print()

print("=" * 70)
print("ORIGINAL COLOR MODES")
print("=" * 70)

for mode, count in mode_counter.most_common():

    percentage = (
        count / total
    ) * 100

    print(
        f"{mode:5} : "
        f"{count:6} "
        f"({percentage:.2f}%)"
    )

print()

print("=" * 70)

if failed == 0:

    print("✅ ALL IMAGES CAN BE CONVERTED TO RGB")

else:

    print("⚠️ SOME IMAGES FAILED RGB CONVERSION")
    print()
    print("Failure report:")
    print(FAILED_FILE)

print("=" * 70)