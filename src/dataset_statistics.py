from pathlib import Path


DATA_DIR = Path("data")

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


def count_images(folder):
    return sum(
        1 for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in EXTENSIONS
    )


if __name__ == "__main__":

    total_main = 0
    total_stress = 0

    print(f"{'Class':<20} {'Main':>10} {'Stress':>10}")
    print("-" * 42)

    for label in CLASS_NAMES:

        main_count = count_images(DATA_DIR / label)
        stress_count = count_images(DATA_DIR / "Stress" / label)

        total_main += main_count
        total_stress += stress_count

        print(f"{label:<20} {main_count:>10} {stress_count:>10}")

    print("-" * 42)
    print(f"{'Total':<20} {total_main:>10} {total_stress:>10}")