import os
import shutil
from pathlib import Path
from typing import List, Tuple

from PIL import Image

DATASET_DIR = Path(r"c:/Nutirvision/food_dataset")
QUARANTINE_DIR = DATASET_DIR / "_quarantine"

# Common image extensions we expect in the dataset
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

def remove_class_folder(class_name: str):
    """Delete a class folder and its contents from the dataset."""
    folder = DATASET_DIR / class_name
    if folder.exists() and folder.is_dir():
        shutil.rmtree(folder)
        print(f"Removed class folder: {folder}")
    else:
        print(f"Class folder not found: {folder}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1].lower() == "remove_class":
        # Usage: python clean_dataset_images.py remove_class Egg
        if len(sys.argv) > 2:
            remove_class_folder(sys.argv[2])
        else:
            print("Please specify a class name to remove.")
        sys.exit(0)
import os
import shutil
from pathlib import Path
from typing import List, Tuple

from PIL import Image


DATASET_DIR = Path(r"c:/Nutirvision/food_dataset")
QUARANTINE_DIR = DATASET_DIR / "_quarantine"

# Common image extensions we expect in the dataset
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}


def is_valid_image(path: Path) -> bool:
    """Return True if the file appears to be a readable image.

    We use PIL to open and verify the image. This detects truncated/corrupt files
    and also ensures palette/transparency issues won't crash typical loaders later.
    """
    try:
        with Image.open(path) as img:
            # verify checks for broken files without decoding full image
            img.verify()
        # Re-open to ensure load works after verify (per PIL docs)
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        return False


def quarantine_file(path: Path) -> None:
    rel = path.relative_to(DATASET_DIR)
    dest = QUARANTINE_DIR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest))


def clean_dataset() -> Tuple[int, int, List[Path]]:
    """Scan the dataset folder and quarantine files that are non-images or invalid.

    Returns: (checked_count, quarantined_count, quarantined_paths)
    """
    if not DATASET_DIR.exists():
        raise SystemExit(f"Dataset directory not found: {DATASET_DIR}")

    checked = 0
    quarantined = 0
    quarantined_paths: List[Path] = []

    for root, _, files in os.walk(DATASET_DIR):
        root_path = Path(root)
        # skip quarantine itself
        if QUARANTINE_DIR in root_path.parents or root_path == QUARANTINE_DIR:
            continue
        for name in files:
            path = root_path / name
            # Skip obvious non-data files (like .DS_Store, Thumbs.db)
            ext = path.suffix.lower()
            checked += 1

            if ext not in ALLOWED_EXTS:
                quarantine_file(path)
                quarantined += 1
                quarantined_paths.append(path)
                continue

            if not is_valid_image(path):
                quarantine_file(path)
                quarantined += 1
                quarantined_paths.append(path)

    return checked, quarantined, quarantined_paths


if __name__ == "__main__":
    checked, quarantined, paths = clean_dataset()
    print(f"Checked files: {checked}")
    print(f"Quarantined (moved) files: {quarantined}")
    if quarantined:
        print("Sample quarantined files (up to 20):")
        for p in paths[:20]:
            print(f" - {p}")
