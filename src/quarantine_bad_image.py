from pathlib import Path
import shutil

# Project root
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Problematic image
bad_image = PROJECT_DIR / "dataset" / "test" / "real" / "5879.jpg"

# Quarantine folder
quarantine_dir = PROJECT_DIR / "quarantine"

# Create quarantine folder
quarantine_dir.mkdir(exist_ok=True)

# Check image exists
if not bad_image.exists():
    print("❌ Image not found:")
    print(bad_image)
    exit()

# Move image
destination = quarantine_dir / bad_image.name

shutil.move(str(bad_image), str(destination))

print("✅ Problematic image moved to quarantine.")
print()
print("From:")
print(bad_image)
print()
print("To:")
print(destination)