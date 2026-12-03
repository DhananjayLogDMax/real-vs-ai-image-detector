from pathlib import Path
import hashlib
from collections import defaultdict

# --------------------------------------------------
# DATASET PATH
# --------------------------------------------------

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


# --------------------------------------------------
# SHA-256
# --------------------------------------------------

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:

        while True:

            data = f.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# --------------------------------------------------
# GET CLASS / SPLIT
# --------------------------------------------------

def get_location_info(file_path):

    parts = file_path.parts

    split = "unknown"
    image_class = "unknown"

    if "train" in parts:
        split = "train"

    elif "test" in parts:
        split = "test"

    if "fake" in parts:
        image_class = "fake"

    elif "real" in parts:
        image_class = "real"

    return split, image_class


# --------------------------------------------------
# START
# --------------------------------------------------

print("=" * 70)
print("EXACT DUPLICATE ANALYSIS")
print("=" * 70)

hash_groups = defaultdict(list)

total_files = 0


# --------------------------------------------------
# SCAN
# --------------------------------------------------

for folder in FOLDERS:

    print()
    print("Scanning:", folder)

    if not folder.exists():

        print("❌ Folder not found")
        continue

    for file in folder.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in EXTENSIONS:
            continue

        total_files += 1

        try:

            file_hash = calculate_hash(file)

            hash_groups[file_hash].append(file)

        except Exception as e:

            print("Could not process:", file)
            print("Error:", e)


# --------------------------------------------------
# FIND DUPLICATE GROUPS
# --------------------------------------------------

duplicate_groups = []

for file_hash, files in hash_groups.items():

    if len(files) > 1:

        duplicate_groups.append(
            (file_hash, files)
        )


# --------------------------------------------------
# DISPLAY DUPLICATES
# --------------------------------------------------

print()
print("=" * 70)
print("DUPLICATE GROUPS")
print("=" * 70)

cross_class_duplicates = 0
cross_split_duplicates = 0

for index, (file_hash, files) in enumerate(
    duplicate_groups, start=1
):

    print()
    print(f"Duplicate Group #{index}")
    print("-" * 70)

    locations = set()
    classes = set()

    for file in files:

        split, image_class = get_location_info(file)

        locations.add(split)
        classes.add(image_class)

        print(f"{split.upper():5} | {image_class.upper():5} | {file}")

    if len(classes) > 1:

        print("🚨 CROSS-CLASS DUPLICATE!")

        cross_class_duplicates += 1

    if len(locations) > 1:

        print("⚠️ CROSS-SPLIT DUPLICATE!")

        cross_split_duplicates += 1


# --------------------------------------------------
# FINAL RESULT
# --------------------------------------------------

duplicate_files = sum(
    len(files) - 1
    for _, files in duplicate_groups
)

print()
print("=" * 70)
print("FINAL DUPLICATE ANALYSIS")
print("=" * 70)

print("Total files scanned       :", total_files)
print("Unique files              :", len(hash_groups))
print("Duplicate groups          :", len(duplicate_groups))
print("Duplicate files           :", duplicate_files)

print()
print("Cross-class duplicate groups :", cross_class_duplicates)
print("Cross-split duplicate groups :", cross_split_duplicates)

print("=" * 70)

print()
print("⚠️ DO NOT DELETE ANY FILES YET.")
print("Review the duplicate groups first.")
print("=" * 70)