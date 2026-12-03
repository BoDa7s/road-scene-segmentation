"""Package the official BDD100K 10K images and semantic masks for the training notebook."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

# SHA-256 of sorted image identifiers (UTF-8, one newline after every identifier).
SPLITS = {
    "train": (7000, "ad81598b5d9aee014a71125148afacaa73e8942a6c11892517d4772418ced899"),
    "val": (1000, "eab0cc40f24ed0957fdee113c464118bdb5b34a331007b9d9b09833f8b60691f"),
    "test": (2000, "aa8ee2d565ee1c06fb419deb7b7972cc594242e1d769259bbc53e1f2b4e8540d"),
}


def build(images, masks, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output path or use the existing ZIP: {output}")
    entries = []
    for split, (expected_count, expected_ids) in SPLITS.items():
        source = sorted((images / split).glob("*.jpg"), key=lambda path: path.stem)
        identifiers = [path.stem for path in source]
        digest = hashlib.sha256(("\n".join(identifiers) + "\n").encode()).hexdigest()
        if len(identifiers) != expected_count or digest != expected_ids:
            raise ValueError(f"Expected the BDD100K 10K {split} split ({expected_count} images) in {images / split}.")
        entries.extend((path, f"bdd100k/seg/images/{split}/{path.name}") for path in source)
        if split != "test":
            label_folder = masks / split
            for name in identifiers:
                path = label_folder / f"{name}.png"
                if not path.is_file():
                    path = label_folder / f"{name}_train_id.png"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing semantic train-ID mask for {split}/{name}")
                entries.append((path, f"bdd100k/seg/labels/{split}/{name}_train_id.png"))
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = ZipFile(output, "x", compression=ZIP_STORED)
    try:
        with archive:
            for path, name in entries:
                archive.write(path, name)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    print(f"Packed {len(entries)} files into {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Path to bdd100k/images/10k")
    parser.add_argument("--masks", type=Path, required=True, help="Path to bdd100k/labels/sem_seg/masks")
    parser.add_argument("--output", type=Path, default=Path("bdd100k-seg.zip"))
    args = parser.parse_args()
    build(args.images, args.masks, args.output)
