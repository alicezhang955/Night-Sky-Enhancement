import os
import random
import shutil
from pathlib import Path

# ---------- CONFIG ----------
DATASET_DIR = Path("full_dataset")          # path to your dataset
OUTPUT_DIR = Path(".")     # output root
TRAIN_RATIO = 0.8                    # 80% train, 20% test
SEED = 42                            # reproducibility
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# ----------------------------


def main():
    random.seed(SEED)

    # Create output directories
    train_dir = OUTPUT_DIR / "train"
    test_dir = OUTPUT_DIR / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Collect images
    images = [
        p for p in DATASET_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    ]

    if len(images) == 0:
        raise RuntimeError("No images found in dataset directory.")

    random.shuffle(images)

    # Split
    train_count = int(len(images) * TRAIN_RATIO)
    train_images = images[:train_count]
    test_images = images[train_count:]

    # Copy files
    for img in train_images:
        shutil.copy2(img, train_dir / img.name)

    for img in test_images:
        shutil.copy2(img, test_dir / img.name)

    print(f"Total images: {len(images)}")
    print(f"Train images: {len(train_images)}")
    print(f"Test images: {len(test_images)}")
    print(f"Saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
