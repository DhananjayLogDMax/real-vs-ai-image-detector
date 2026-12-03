from pathlib import Path
from PIL import Image
from collections import Counter

DATASET_DIR = Path(
    r"C:\Users\LogDMax\Desktop\Real-AI-Image-Detector\dataset"
)

classes = {
    "TRAIN FAKE": DATASET_DIR / "train" / "fake",
    "TRAIN REAL": DATASET_DIR / "train" / "real",
    "TEST FAKE": DATASET_DIR / "test" / "fake",
    "TEST REAL": DATASET_DIR / "test" / "real",
}

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}

for class_name, folder in classes.items():

    print("\n" + "=" * 60)
    print(class_name)
    print("=" * 60)

    format_counter = Counter()
    mode_counter = Counter()

    total = 0

    if not folder.exists():
        print("Folder not found:", folder)
        continue

    for file in folder.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:

            with Image.open(file) as img:

                format_counter[img.format] += 1
                mode_counter[img.mode] += 1

                total += 1

        except Exception:
            pass

    print("\nTotal images:", total)

    print("\nFormats:")

    for fmt, count in format_counter.most_common():

        percentage = (count / total) * 100

        print(
            f"{fmt:10} : "
            f"{count:6} "
            f"({percentage:.2f}%)"
        )

    print("\nColor modes:")

    for mode, count in mode_counter.most_common():

        percentage = (count / total) * 100

        print(
            f"{mode:10} : "
            f"{count:6} "
            f"({percentage:.2f}%)"
        )


print("\n" + "=" * 60)
print("CLASS ANALYSIS COMPLETE")
print("=" * 60)