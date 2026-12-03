from pathlib import Path
import shutil

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\LogDMax\Desktop\Real-AI-Image-Detector"
)

DATASET_DIR = PROJECT_DIR / "dataset"

QUARANTINE_DIR = (
    PROJECT_DIR / "quarantine" / "corrupted"
)

# ============================================================
# CORRUPTED FILES
# ============================================================

BAD_FILES = [

    # TRAIN / FAKE
    DATASET_DIR / "train" / "fake" / "12854.jpg",
    DATASET_DIR / "train" / "fake" / "8022.jpg",
    DATASET_DIR / "train" / "fake" / "8038.jpg",

    # TRAIN / REAL
    DATASET_DIR / "train" / "real" / "0038.jpg",
    DATASET_DIR / "train" / "real" / "12094.jpg",
    DATASET_DIR / "train" / "real" / "13021.jpg",
    DATASET_DIR / "train" / "real" / "15963.jpg",
    DATASET_DIR / "train" / "real" / "16011.jpg",
    DATASET_DIR / "train" / "real" / "20664.jpg",
    DATASET_DIR / "train" / "real" / "21610.jpg",
    DATASET_DIR / "train" / "real" / "5179.jpg",
    DATASET_DIR / "train" / "real" / "20964.jpg",

    # TEST / REAL
    DATASET_DIR / "test" / "real" / "5197.jpg",
    DATASET_DIR / "test" / "real" / "5325.jpg",

]


# ============================================================
# START
# ============================================================

print("=" * 70)
print("CORRUPTED IMAGE QUARANTINE")
print("=" * 70)

print()
print("Files to quarantine:", len(BAD_FILES))
print()

QUARANTINE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

moved = 0
missing = 0


# ============================================================
# MOVE FILES
# ============================================================

for file in BAD_FILES:

    print("Checking:", file)

    if not file.exists():

        print("❌ NOT FOUND")
        missing += 1
        print()

        continue

    # Preserve train/test/class structure
    relative_path = file.relative_to(DATASET_DIR)

    destination = (
        QUARANTINE_DIR / relative_path
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.move(
        str(file),
        str(destination)
    )

    print("✅ Moved to:", destination)

    moved += 1
    print()


# ============================================================
# FINAL RESULT
# ============================================================

print("=" * 70)
print("QUARANTINE RESULT")
print("=" * 70)

print()
print("Expected files :", len(BAD_FILES))
print("Moved files    :", moved)
print("Missing files  :", missing)

print()
print("Quarantine location:")
print(QUARANTINE_DIR)

print("=" * 70)