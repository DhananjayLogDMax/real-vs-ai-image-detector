from pathlib import Path
import hashlib
import shutil

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\LogDMax\Desktop\Real-AI-Image-Detector"
)

DATASET_DIR = PROJECT_DIR / "dataset"

QUARANTINE_DIR = PROJECT_DIR / "quarantine" / "duplicates"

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
# SAFETY SWITCH
# ============================================================

# First run = preview only.
# Nothing will be moved.
DRY_RUN = False

# After checking the preview, change:
# DRY_RUN = False
# to actually move duplicates.
# ============================================================


def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:

        while True:

            data = f.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


def get_split_and_class(file_path):

    parts = file_path.parts

    if "train" in parts:
        split = "train"
    elif "test" in parts:
        split = "test"
    else:
        split = "unknown"

    if "fake" in parts:
        image_class = "fake"
    elif "real" in parts:
        image_class = "real"
    else:
        image_class = "unknown"

    return split, image_class


def unique_destination(destination):

    if not destination.exists():
        return destination

    counter = 1

    while True:

        new_name = (
            destination.stem
            + f"_duplicate_{counter}"
            + destination.suffix
        )

        new_destination = destination.parent / new_name

        if not new_destination.exists():
            return new_destination

        counter += 1


# ============================================================
# START
# ============================================================

print("=" * 70)
print("SAFE DUPLICATE QUARANTINE")
print("=" * 70)

print()
print("Dataset:")
print(DATASET_DIR)

print()
print("Quarantine:")
print(QUARANTINE_DIR)

print()

if DRY_RUN:
    print("MODE: PREVIEW ONLY")
    print("No files will be moved.")
else:
    print("MODE: APPLY")
    print("Duplicate files WILL be moved.")

print()


# ============================================================
# CREATE HASH GROUPS
# ============================================================

hash_groups = {}

total_files = 0

for folder in FOLDERS:

    print("Scanning:", folder)

    if not folder.exists():
        print("Folder not found:", folder)
        continue

    for file in folder.iterdir():

        if not file.is_file():
            continue

        if file.suffix.lower() not in EXTENSIONS:
            continue

        total_files += 1

        try:

            file_hash = calculate_hash(file)

            if file_hash not in hash_groups:
                hash_groups[file_hash] = []

            hash_groups[file_hash].append(file)

        except Exception as e:

            print("Could not process:", file)
            print("Error:", e)


# ============================================================
# FIND DUPLICATE GROUPS
# ============================================================

duplicate_groups = [
    files
    for files in hash_groups.values()
    if len(files) > 1
]


print()
print("=" * 70)
print("DUPLICATE GROUPS FOUND:", len(duplicate_groups))
print("=" * 70)


files_to_move = []

group_number = 0


# ============================================================
# DECIDE WHICH FILE TO KEEP
# ============================================================

for files in duplicate_groups:

    group_number += 1

    print()
    print("-" * 70)
    print(f"GROUP #{group_number}")

    test_files = []
    train_files = []

    for file in files:

        split, image_class = get_split_and_class(file)

        print(
            f"{split.upper():5} | "
            f"{image_class.upper():5} | "
            f"{file}"
        )

        if split == "test":
            test_files.append(file)
        else:
            train_files.append(file)

    # --------------------------------------------------------
    # PRIORITY:
    # If a test copy exists, keep ONE test copy.
    # This protects the test set.
    # --------------------------------------------------------

    if test_files:

        keep_file = test_files[0]

        print()
        print("KEEP:", keep_file)

        # Move all other test copies
        for file in test_files[1:]:
            files_to_move.append(file)

        # Move all train copies
        for file in train_files:
            files_to_move.append(file)

    else:

        # No test copy.
        # Keep first training copy.
        keep_file = files[0]

        print()
        print("KEEP:", keep_file)

        # Move remaining copies
        for file in files[1:]:
            files_to_move.append(file)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 70)
print("CLEANUP PLAN")
print("=" * 70)

print("Total files scanned :", total_files)
print("Duplicate groups    :", len(duplicate_groups))
print("Files to quarantine :", len(files_to_move))

print()


# ============================================================
# PREVIEW / MOVE
# ============================================================

if len(files_to_move) == 0:

    print("✅ No duplicate files need to be moved.")

else:

    print("FILES SELECTED FOR QUARANTINE:")
    print()

    for file in files_to_move:
        print("→", file)

    print()

    if DRY_RUN:

        print("=" * 70)
        print("PREVIEW COMPLETE")
        print("=" * 70)
        print()
        print("No files were moved.")
        print()
        print("If the list looks correct, change:")
        print()
        print("DRY_RUN = True")
        print()
        print("to:")
        print()
        print("DRY_RUN = False")
        print()
        print("Then run the script again.")

    else:

        QUARANTINE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        moved = 0

        for file in files_to_move:

            # Preserve dataset structure inside quarantine
            relative_path = file.relative_to(DATASET_DIR)

            destination = (
                QUARANTINE_DIR / relative_path
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            destination = unique_destination(
                destination
            )

            shutil.move(
                str(file),
                str(destination)
            )

            moved += 1

        print("=" * 70)
        print("QUARANTINE COMPLETE")
        print("=" * 70)

        print()
        print("Files moved:", moved)

        print()
        print("Quarantine location:")
        print(QUARANTINE_DIR)

print()
print("=" * 70)