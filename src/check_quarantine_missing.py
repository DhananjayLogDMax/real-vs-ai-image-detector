
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
QUARANTINE = ROOT / "quarantine"

FOLDERS = {
    "train/fake": 24000,
    "train/real": 24000,
    "test/fake": 6000,
    "test/real": 6000,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

print("=" * 65)
print("MISSING FILES - QUARANTINE RECONCILIATION")
print("=" * 65)

for folder, expected in FOLDERS.items():
    dataset_folder = DATASET / folder
    present_numbers = set()

    for file in dataset_folder.iterdir():
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                present_numbers.add(int(file.stem))
            except ValueError:
                pass

    missing = sorted(set(range(1, expected + 1)) - present_numbers)

    found_in_quarantine = []
    not_found = []

    for number in missing:
        filename = f"{number:04d}"

        matches = [
            p for p in QUARANTINE.rglob("*")
            if p.is_file()
            and p.stem == filename
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if matches:
            found_in_quarantine.extend(matches)
        else:
            not_found.append(filename)

    print(f"\nFolder: {folder}")
    print(f"Missing sequence numbers: {len(missing)}")
    print(f"Found in quarantine: {len(found_in_quarantine)}")
    print(f"Not found in quarantine: {len(not_found)}")

    if found_in_quarantine:
        print("\nQuarantine matches:")
        for path in found_in_quarantine:
            print("  ", path.relative_to(ROOT))

    if not_found:
        print("\nNot found:")
        print("  ", ", ".join(not_found))

print("\n" + "=" * 65)
print("RECONCILIATION COMPLETED")
print("=" * 65)
