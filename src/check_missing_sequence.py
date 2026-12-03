
from pathlib import Path
from collections import Counter
import csv
import re

# Project root automatically detect
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
REPORT_DIR = PROJECT_ROOT / "results" / "sequence_audit"

FOLDERS = [
    "train/fake",
    "train/real",
    "test/fake",
    "test/real",
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"
}

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def extract_number(filename):
    """
    Extract the last numeric sequence from filename.
    Examples:
      image_001.jpg -> 1
      0038.jpg      -> 38
      fake-125.png  -> 125
    """
    matches = re.findall(r"\d+", Path(filename).stem)

    if not matches:
        return None

    return int(matches[-1])


def audit_folder(relative_folder):
    folder = DATASET_DIR / relative_folder

    print(f"\nScanning: {relative_folder}")

    if not folder.exists():
        print("ERROR: Folder does not exist!")
        return None

    files = [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    numbers = []
    invalid_names = []
    number_to_files = {}

    for file in files:
        number = extract_number(file.name)

        if number is None:
            invalid_names.append(file.name)
            continue

        numbers.append(number)
        number_to_files.setdefault(number, []).append(file.name)

    if numbers:
        minimum = min(numbers)
        maximum = max(numbers)

        # Missing numbers between minimum and maximum
        present_numbers = set(numbers)
        missing_numbers = sorted(
            set(range(minimum, maximum + 1)) - present_numbers
        )
    else:
        minimum = None
        maximum = None
        missing_numbers = []

    # Different files having the same extracted number
    duplicate_numbers = {
        number: names
        for number, names in number_to_files.items()
        if len(names) > 1
    }

    print(f"Total images       : {len(files)}")
    print(f"Numbered images    : {len(numbers)}")
    print(f"Invalid filenames  : {len(invalid_names)}")
    print(f"Duplicate numbers  : {len(duplicate_numbers)}")
    print(f"Missing numbers    : {len(missing_numbers)}")

    if numbers:
        print(f"Sequence range     : {minimum} to {maximum}")

    if missing_numbers:
        print("\nMissing sequence numbers:")
        print(missing_numbers)

    if invalid_names:
        print("\nFiles without numbers:")
        for name in invalid_names:
            print(" ", name)

    if duplicate_numbers:
        print("\nDuplicate sequence numbers:")
        for number, names in duplicate_numbers.items():
            print(f"  {number}: {names}")

    # Save missing numbers
    missing_file = REPORT_DIR / (
        relative_folder.replace("/", "_") + "_missing.txt"
    )

    with missing_file.open("w", encoding="utf-8") as f:
        f.write(f"Folder: {relative_folder}\n")
        f.write(f"Total images: {len(files)}\n")
        f.write(f"Sequence range: {minimum} to {maximum}\n\n")

        for number in missing_numbers:
            f.write(f"Missing number: {number}\n")

    return {
        "folder": relative_folder,
        "total_images": len(files),
        "numbered_images": len(numbers),
        "invalid_filenames": len(invalid_names),
        "duplicate_numbers": len(duplicate_numbers),
        "missing_numbers": len(missing_numbers),
        "minimum": minimum,
        "maximum": maximum,
        "missing_list": ", ".join(map(str, missing_numbers)),
    }


def main():
    print("=" * 65)
    print("DATASET IMAGE SEQUENCE AUDIT")
    print("=" * 65)

    if not DATASET_DIR.exists():
        print(f"Dataset folder not found: {DATASET_DIR}")
        return

    results = []

    for folder in FOLDERS:
        result = audit_folder(folder)

        if result:
            results.append(result)

    # Save combined CSV report
    csv_path = REPORT_DIR / "sequence_audit_summary.csv"

    if results:
        with csv_path.open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "=" * 65)
    print("AUDIT COMPLETED")
    print(f"Reports saved in: {REPORT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
