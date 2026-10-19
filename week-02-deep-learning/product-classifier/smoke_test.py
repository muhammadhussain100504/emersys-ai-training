"""End-to-end check that everything is installed and wired correctly (~1 minute on CPU).

  python smoke_test.py

Creates tiny synthetic 'product' images (coloured shapes), trains 3 epochs,
resumes for 1 more, evaluates, and runs inference. Nothing is downloaded.
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw


def make_fake_dataset(root: Path, n_per_class=40, size=48):
    random.seed(0)
    colors = {"circle": (220, 40, 40), "square": (40, 90, 220), "triangle": (40, 180, 70)}
    for cls, col in colors.items():
        (root / cls).mkdir(parents=True)
        for i in range(n_per_class):
            img = Image.new("RGB", (size, size), (random.randint(200, 255),) * 3)
            d = ImageDraw.Draw(img)
            o = random.randint(4, 10)
            if cls == "circle":
                d.ellipse([o, o, size - o, size - o], fill=col)
            elif cls == "square":
                d.rectangle([o, o, size - o, size - o], fill=col)
            else:
                d.polygon([(size // 2, o), (o, size - o), (size - o, size - o)], fill=col)
            img.save(root / cls / f"{i}.png")


def run(cmd):
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    py = sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_fake_dataset(tmp / "data")
        common = ["--checkpoint-dir", str(tmp / "ckpt"), "--results-dir", str(tmp / "res")]
        base = [py, "train.py", "--dataset", "folder", "--data-dir", str(tmp / "data"),
                "--img-size", "32", "--batch-size", "16", "--num-workers", "0",
                "--log-dir", str(tmp / "runs"), "--run-name", "smoke"] + common
        run(base + ["--epochs", "3"])
        run(base + ["--epochs", "4", "--resume", str(tmp / "ckpt" / "smoke" / "last.pt")])
        run([py, "evaluate.py", "--run-name", "smoke", "--num-workers", "0"] + common)
        run([py, "infer.py", "--run-name", "smoke", "--checkpoint-dir", str(tmp / "ckpt"),
             "--images", str(tmp / "data" / "circle" / "0.png"), str(tmp / "data" / "square" / "1.png")])
        for f in ["training_curves.png", "confusion_matrix.png", "REPORT.md", "metrics.json"]:
            assert (tmp / "res" / "smoke" / f).exists(), f"missing {f}"
        assert (tmp / "ckpt" / "smoke" / "best.pt").exists()
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
