from pathlib import Path
from PIL import Image
from collections import Counter

# --------------------------------------------------
# DATASET PATH
# --------------------------------------------------

DATASET_DIR = Path(
    r"C:\Users\LogDMax\Desktop\Real-AI-Image-Detector\dataset"
)

folders = [
    DATASET_DIR / "train" / "fake",
    DATASET_DIR / "train" / "real",
    DATASET_DIR / "test" / "fake",
    DATASET_DIR / "test" / "real"
]

# --------------------------------------------------
# COUNTERS
# --------------------------------------------------

format_counter = Counter()
mode_counter = Counter()
resolution_counter = Counter()

total = 0
failed = 0

# --------------------------------------------------
# ANALYSIS
# --------------------------------------------------

for folder in folders:

    print("\n" + "=" * 60)
    print("Analyzing:", folder)
    print("=" * 60)

    if not folder.exists():
        print("Folder not found:", folder)
        continue

    folder_count = 0

    for file in folder.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in {
            ".jpg", ".jpeg", ".png", ".webp", ".bmp"
        }:
            continue

        try:

            with Image.open(file) as img:

                width, height = img.size

                image_format = img.format
                image_mode = img.mode

                format_counter[image_format] += 1
                mode_counter[image_mode] += 1
                resolution_counter[(width, height)] += 1

                total += 1
                folder_count += 1

        except Exception:
            failed += 1

    print("Images analyzed:", folder_count)


# --------------------------------------------------
# FINAL STATISTICS
# --------------------------------------------------

print("\n")
print("=" * 60)
print("DATASET ANALYSIS RESULT")
print("=" * 60)

print("\nTotal valid images analyzed:", total)
print("Failed images:", failed)


# --------------------------------------------------
# IMAGE FORMATS
# --------------------------------------------------

print("\n" + "=" * 60)
print("IMAGE FORMATS")
print("=" * 60)

for fmt, count in format_counter.most_common():
    percentage = (count / total) * 100
    print(f"{fmt:10} : {count:6} ({percentage:.2f}%)")


# --------------------------------------------------
# COLOR MODES
# --------------------------------------------------

print("\n" + "=" * 60)
print("COLOR MODES")
print("=" * 60)

for mode, count in mode_counter.most_common():
    percentage = (count / total) * 100
    print(f"{mode:10} : {count:6} ({percentage:.2f}%)")


# --------------------------------------------------
# TOP RESOLUTIONS
# --------------------------------------------------

print("\n" + "=" * 60)
print("TOP 20 RESOLUTIONS")
print("=" * 60)

for (width, height), count in resolution_counter.most_common(20):

    percentage = (count / total) * 100

    print(
        f"{width} x {height}"
        f" : {count:6}"
        f" ({percentage:.2f}%)"
    )


print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)