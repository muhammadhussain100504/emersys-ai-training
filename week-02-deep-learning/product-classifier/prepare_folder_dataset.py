"""Build a folder-per-class dataset from the Kaggle "Fashion Product Images (Small)" download.

That dataset has ~44,000 real product photos in 143 article types (Watches, Handbags, Jackets,
Casual Shoes, Tshirts, ...). Pick the categories you care about and this script copies them into

    out_dir/<Category>/<id>.jpg          <- the layout `train.py --dataset folder` expects

Get the data in Colab (needs a free Kaggle account + API token, kaggle.json):
    !pip -q install kaggle
    !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
    !kaggle datasets download -d paramaggarwal/fashion-product-images-small -p /content
    !unzip -q /content/fashion-product-images-small.zip -d /content/fashion_raw

Then:
    python prepare_folder_dataset.py --src /content/fashion_raw --list
    python prepare_folder_dataset.py --src /content/fashion_raw --out /content/products \
        --types Watches Handbags Jackets "Casual Shoes" Tshirts --max-per-class 600

Add your own classes (for example phones) by dropping extra folders of images next to the others.
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


def read_styles(src: Path):
    """Return (images_dir, {articleType: [image_path, ...]}). Tolerant of the CSV's messy rows."""
    candidates = sorted(src.rglob("styles.csv"))
    if not candidates:
        raise SystemExit(f"styles.csv not found under {src}")
    styles = candidates[0]
    images_dir = styles.parent / "images"
    if not images_dir.is_dir():
        raise SystemExit(f"images/ folder not found next to {styles}")

    by_type = defaultdict(list)
    with open(styles, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        next(reader, None)                                   # header
        for row in reader:
            if len(row) < 5 or not row[0].strip().isdigit():
                continue                                      # skip malformed rows
            img = images_dir / f"{row[0].strip()}.jpg"
            if img.exists():
                by_type[row[4].strip()].append(img)           # column 4 = articleType
    return images_dir, by_type


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="folder containing styles.csv and images/")
    p.add_argument("--out", default="products")
    p.add_argument("--types", nargs="+", help="articleType names to keep (see --list)")
    p.add_argument("--max-per-class", type=int, default=600)
    p.add_argument("--list", action="store_true", help="print the 40 biggest article types and exit")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    _, by_type = read_styles(Path(args.src))
    if args.list or not args.types:
        print("Largest article types (name: images):")
        for name, imgs in sorted(by_type.items(), key=lambda kv: -len(kv[1]))[:40]:
            print(f"  {name}: {len(imgs)}")
        return

    lookup = {k.lower(): k for k in by_type}
    random.seed(args.seed)
    out = Path(args.out)
    for t in args.types:
        key = lookup.get(t.lower())
        if key is None:
            print(f"! '{t}' not found (use --list to see valid names)")
            continue
        imgs = by_type[key]
        random.shuffle(imgs)
        chosen = imgs[: args.max_per_class]
        dest = out / key.replace("/", "_")
        dest.mkdir(parents=True, exist_ok=True)
        for img in chosen:
            shutil.copy2(img, dest / img.name)
        print(f"{key:<20s} {len(chosen):>5d} images -> {dest}")
    print(f"\nDone. Train with:\n  python train.py --dataset folder --data-dir {out} --model simple_cnn "
          f"--img-size 64 --class-weights --run-name products_cnn")


if __name__ == "__main__":
    main()
