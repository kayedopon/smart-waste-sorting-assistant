
import csv
from pathlib import Path


DATA_DIR = Path("data")
METADATA_PATH = DATA_DIR / "metadata.csv"

CLASS_NAMES = [
    "Electronics",
    "Glass",
    "Metal",
    "Organic_waste",
    "Paper",
    "Plastic",
    "Reject",
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

COLUMNS = [
    "image_path",
    "class_label",
    "split",
    "collector",
    "source_group",
    "device",
    "location",
    "lighting",
    "session_id",
]



def collect_images(folder, label, split):

    rows = []

    for path in sorted(folder.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        rows.append({
            "image_path": path.relative_to(DATA_DIR).as_posix(),
            "class_label": label,
            "split": split,
            "collector": "unknown",
            "source_group": "unknown",
            "device": "unknown",
            "location": "unknown",
            "lighting": "unknown",
            "session_id": "unknown",
        })

    return rows

def generate_metadata():
    print("Generating metadata...")
    print("Working directory:", Path.cwd())
    print("Data directory exists:", DATA_DIR.exists())
    print("Metadata destination:", METADATA_PATH.resolve())

    rows = []

    for label in CLASS_NAMES:

        main_folder = DATA_DIR / label
        stress_folder = DATA_DIR / "Stress" / label

        rows.extend(
            collect_images(main_folder, label, "unassigned")
        )

        rows.extend(
            collect_images(stress_folder, label, "stress")
        )

    with METADATA_PATH.open("x", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=COLUMNS)

        writer.writeheader()
        writer.writerows(rows)

    print(f"Metadata saved to: {METADATA_PATH}")
    print(f"Main images: {sum(r['split'] == 'unassigned' for r in rows)}")
    print(f"Stress images: {sum(r['split'] == 'stress' for r in rows)}")
    print(f"Total images: {len(rows)}")


if __name__ == "__main__":

    generate_metadata()
