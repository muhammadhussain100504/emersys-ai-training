"""Classify product images with one or MORE trained models (handy for comparing runs).

  # one model, two images
  python infer.py --run-name simple_cnn_adamw_lr0.001_bs64 --images shoe.jpg bag.png

  # compare all your models on the same images (or a whole folder of images)
  python infer.py --run-name run_a run_b run_c --images my_test_images/ --top-k 3 --save-viz preds.png

  # explicit checkpoint paths
  python infer.py --checkpoint ../checkpoints/run_a/best.pt --images photo.jpg

Custom-photo options for Fashion-MNIST models: --invert (white-background photos), --pad-square.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from data import preprocess_image
from models import build_model
from utils import get_device, load_checkpoint

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(ckpt_path, device):
    ckpt = load_checkpoint(ckpt_path, device)
    meta, classes = ckpt["meta"], ckpt["classes"]
    model = build_model(ckpt["model_name"], meta["in_channels"], len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, meta, classes


@torch.no_grad()
def predict_probs(model, path, meta, device, invert=False, pad_square=False):
    """Softmax probabilities over ALL classes (CPU tensor)."""
    x = preprocess_image(path, meta, invert=invert, pad_square=pad_square).to(device)
    return torch.softmax(model(x), dim=1)[0].cpu()


def topk_from_probs(probs, classes, k=3):
    conf, idx = probs.topk(min(k, len(classes)))
    return [(classes[int(i)], float(c)) for c, i in zip(conf, idx)]


def predict_image(model, path, meta, classes, device, top_k=3, invert=False, pad_square=False):
    return topk_from_probs(predict_probs(model, path, meta, device, invert, pad_square), classes, top_k)


def ensemble_verdict(probs_list, classes, min_conf=0.6):
    """Average the models' probabilities and decide whether to trust the answer.

    A softmax classifier MUST pick one of its classes, even for things it has never seen
    (a watch shown to a clothing model). So we flag an answer as NOT SURE when the averaged
    confidence is low or most models disagree. This reduces, but does not remove, wrong
    confident answers: the real fix for unseen objects is training data that contains them.
    """
    avg = torch.stack(probs_list).mean(0)
    conf, idx = avg.max(0)
    agree = sum(int(p.argmax()) == int(idx) for p in probs_list)
    sure = float(conf) >= min_conf and agree > len(probs_list) / 2
    return {"label": classes[int(idx)], "confidence": float(conf), "agree": agree,
            "n_models": len(probs_list), "sure": bool(sure), "min_conf": min_conf}


def expand_images(items):
    """Accept image files and/or folders."""
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        else:
            paths.append(p)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", nargs="+", required=True, help="image files and/or folders")
    p.add_argument("--run-name", nargs="+", default=None, help="one or more run names")
    p.add_argument("--checkpoint", nargs="+", default=None, help="one or more explicit best.pt paths")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--min-conf", type=float, default=0.6,
                   help="below this averaged confidence (or if models disagree) the verdict is NOT SURE")
    p.add_argument("--invert", action="store_true", help="invert light/dark (white-background photos)")
    p.add_argument("--pad-square", action="store_true", help="pad to square instead of squashing")
    p.add_argument("--save-viz", default=None, help="save a picture of predictions to this path")
    args = p.parse_args()

    if args.checkpoint:
        ckpts = [Path(c) for c in args.checkpoint]
    elif args.run_name:
        ckpts = [Path(args.checkpoint_dir) / r / "best.pt" for r in args.run_name]
    else:
        p.error("give --run-name or --checkpoint")
    names = [c.parent.name for c in ckpts]

    device = get_device()
    models = [load_model(c, device) for c in ckpts]
    paths = expand_images(args.images)
    if not paths:
        p.error("no images found")

    all_results = []
    same_classes = all(m[2] == models[0][2] for m in models)
    for path in paths:
        print(f"\n{path}")
        per_model, probs_list = [], []
        for name, (model, meta, classes) in zip(names, models):
            probs = predict_probs(model, path, meta, device, args.invert, args.pad_square)
            preds = topk_from_probs(probs, classes, args.top_k)
            probs_list.append(probs)
            per_model.append((name, preds))
            line = " | ".join(f"{c} {conf:.1%}" for c, conf in preds)
            print(f"  {name}\n      {line}")
        verdict = None
        if same_classes:
            verdict = ensemble_verdict(probs_list, models[0][2], args.min_conf)
            tag = "VERDICT" if verdict["sure"] else "NOT SURE (closest guess)"
            print(f"  >> {tag}: {verdict['label']} (avg confidence {verdict['confidence']:.1%}, "
                  f"{verdict['agree']}/{verdict['n_models']} models agree)")
        all_results.append((path, per_model, verdict))

    if args.save_viz:
        n = len(all_results)
        cols = min(n, 4); rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, (3.2 + 0.45 * len(names)) * rows))
        axes = [axes] if n == 1 else list(getattr(axes, "ravel", lambda: axes)())
        for ax in axes:
            ax.axis("off")
        for ax, (path, per_model, verdict) in zip(axes, all_results):
            ax.imshow(Image.open(path).convert("RGB"))
            title = "\n".join(f"{nm[:28]}: {pr[0][0]} {pr[0][1]:.0%}" for nm, pr in per_model)
            if verdict:
                title = (f"{verdict['label']} {verdict['confidence']:.0%}" if verdict["sure"] else "NOT SURE") + "\n" + title
            ax.set_title(title, fontsize=7)
        plt.tight_layout(); plt.savefig(args.save_viz, dpi=150)
        print(f"\nSaved visualisation to {args.save_viz}")


if __name__ == "__main__":
    main()
