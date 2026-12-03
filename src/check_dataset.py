from pathlib import Path
from PIL import Image

DATASET_DIR = Path(r"C:\Users\LogDMax\Desktop\Real-AI-Image-Detector\dataset")

folders = [
    DATASET_DIR / "train" / "fake",
    DATASET_DIR / "train" / "real",
    DATASET_DIR / "test" / "fake",
    DATASET_DIR / "test" / "real"
]

print("=" * 60)
print("DATASET QUALITY CHECK")
print("=" * 60)

print("Dataset path:")
print(DATASET_DIR)
print()

total = 0
valid = 0
corrupted = 0

for folder in folders:

    print("-" * 60)
    print("Checking:", folder)

    if not folder.exists():
        print("❌ FOLDER NOT FOUND")
        continue

    folder_total = 0
    folder_valid = 0
    folder_corrupt = 0

    for file in folder.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".webp", ".bmp"
        }:
            continue

        folder_total += 1
        total += 1

        try:
            with Image.open(file) as img:
                img.verify()

            folder_valid += 1
            valid += 1

        except Exception as e:
            folder_corrupt += 1
            corrupted += 1

            print()
            print("⚠️ PROBLEM IMAGE:")
            print("File:", file)
            print("Error:", type(e).__name__)
            print("Details:", e)
            print()

    print("Images found :", folder_total)
    print("Valid images :", folder_valid)
    print("Corrupted    :", folder_corrupt)

print()
print("=" * 60)
print("FINAL RESULT")
print("=" * 60)

print("Total images checked :", total)
print("Valid images         :", valid)
print("Corrupted images     :", corrupted)

print("=" * 60)

if corrupted == 0:
    print("✅ No corrupted images found.")
else:
    print("⚠️ Corrupted images found.")