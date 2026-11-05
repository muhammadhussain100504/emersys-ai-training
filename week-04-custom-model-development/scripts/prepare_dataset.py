from pathlib import Path
from collections import Counter
from PIL import Image
import hashlib
import pandas as pd
import json

# Project folders
DATA_DIR = Path("data/raw")
REPORT_DIR = Path("reports")
MANIFEST_DIR = Path("manifests")

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

records = []
invalid_images = []
duplicate_images = []
seen_hashes = {}

# Check that the dataset folder exists
if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATA_DIR}"
    )

# Search all image files inside nested folders
for image_path in sorted(DATA_DIR.rglob("*")):
    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    # Find class name from parent folders
    parent_names = [part.lower() for part in image_path.parts]
    class_name = None

    for name in reversed(parent_names[:-1]):
        if name in {"free", "busy"}:
            class_name = name
            break

    if class_name is None:
        print(f"Skipping image without known class: {image_path}")
        continue

    try:
        # Validate image file
        with Image.open(image_path) as img:
            img.verify()

        # Calculate exact file fingerprint
        file_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        record = {
            "image_path": image_path.as_posix(),
            "class_name": class_name,
            "sha256": file_hash,
        }

        if file_hash in seen_hashes:
            duplicate_images.append({
                "image_path": str(image_path),
                "duplicate_of": seen_hashes[file_hash],
            })
            record["is_duplicate"] = True
        else:
            seen_hashes[file_hash] = str(image_path)
            record["is_duplicate"] = False

        records.append(record)

    except Exception as error:
        invalid_images.append({
            "image_path": str(image_path),
            "error": str(error),
        })

# Save the inspection manifest
df = pd.DataFrame(records)

if not df.empty:
    df.to_csv(
        MANIFEST_DIR / "dataset_inspection.csv",
        index=False
    )

# Count only valid, non-duplicate images for initial statistics
if not df.empty:
    clean_df = df[df["is_duplicate"] == False]
    class_counts = clean_df["class_name"].value_counts().to_dict()
else:
    class_counts = {}

report = {
    "valid_image_files": len(records),
    "invalid_image_count": len(invalid_images),
    "duplicate_image_count": len(duplicate_images),
    "unique_class_counts": class_counts,
    "invalid_images": invalid_images,
    "duplicate_images": duplicate_images,
}

(REPORT_DIR / "cleanup_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("Class counts:", class_counts)
print("Invalid images:", len(invalid_images))
print("Exact duplicates:", len(duplicate_images))
print("Report saved in reports/cleanup_report.json")
