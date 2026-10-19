"""FastAPI app: test your trained models on custom images from a web page (no JavaScript needed).

Run from the project folder:
    uvicorn api:app --reload
Open http://127.0.0.1:8000

What it does
  GET  /          upload form: pick one or many images, choose models, get predictions
  POST /          same page with results (original image, what the model actually sees, top-k bars)
  POST /predict   JSON API (also try it at /docs)
  GET  /models    loaded models      GET /classes   class names      GET /health

Settings (environment variables, all optional)
  CHECKPOINT_DIR   folder holding <run>/best.pt            default: checkpoints
  RUNS             comma-separated run names to load       default: every run found
  MODEL_ARCH       simple_cnn | resnet18 | all             default: simple_cnn
  CHECKPOINT       a single explicit best.pt path          (overrides the above)
Git Bash example:  RUNS=simple_cnn_sgd,simple_cnn_no_aug uvicorn api:app --reload
"""
import base64
import html
import io
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

from data import preprocess_image
from infer import ensemble_verdict, load_model, predict_probs, topk_from_probs
from models import SimpleCNN
from utils import denormalize, get_device

CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "checkpoints")
RUNS = [r.strip() for r in os.environ.get("RUNS", "").split(",") if r.strip()]
MODEL_ARCH = os.environ.get("MODEL_ARCH", "simple_cnn")
SINGLE_CHECKPOINT = os.environ.get("CHECKPOINT")
MAX_BYTES = 10 * 1024 * 1024
state = {"models": {}}


@asynccontextmanager
async def lifespan(app):
    """Load every model once at startup (not per request)."""
    device = get_device()
    if SINGLE_CHECKPOINT:
        paths = {Path(SINGLE_CHECKPOINT).parent.name: Path(SINGLE_CHECKPOINT)}
    else:
        names = RUNS or sorted(p.parent.name for p in Path(CHECKPOINT_DIR).glob("*/best.pt"))
        paths = {n: Path(CHECKPOINT_DIR) / n / "best.pt" for n in names}
    for name, path in paths.items():
        model, meta, classes = load_model(path, device)
        arch = "simple_cnn" if isinstance(model, SimpleCNN) else "resnet18"
        if MODEL_ARCH != "all" and arch != MODEL_ARCH:
            print(f"Skipping {name} ({arch})")
            continue
        state["models"][name] = (model, meta, classes)
        print(f"Loaded {name} ({arch})")
    if not state["models"]:
        raise RuntimeError(f"No models loaded. Looked in '{CHECKPOINT_DIR}/<run>/best.pt'. "
                           "Set CHECKPOINT_DIR / RUNS, or train first.")
    state["device"] = device
    yield


app = FastAPI(title="Product Classifier", version="2.0", lifespan=lifespan)


# --------------------------------------------------------------------------- helpers
def check_image(data: bytes, filename: str) -> None:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{filename}: image too large (max 10 MB).")
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        raise HTTPException(400, f"{filename}: not a valid image file.")


def run_models(data: bytes, run_names, top_k, invert, pad_square, min_conf=0.6):
    names = [n for n in (run_names or state["models"]) if n in state["models"]]
    if not names:
        raise HTTPException(400, "None of the requested models are loaded.")
    out, probs_list, class_lists = [], [], []
    for name in names:
        model, meta, classes = state["models"][name]
        t0 = time.perf_counter()
        probs = predict_probs(model, io.BytesIO(data), meta, state["device"], invert, pad_square)
        preds = topk_from_probs(probs, classes, top_k)
        probs_list.append(probs)
        class_lists.append(classes)
        out.append({"run": name, "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "predictions": [{"class": c, "confidence": round(p, 4)} for c, p in preds]})
    ensemble = None
    if all(c == class_lists[0] for c in class_lists):       # models share the same classes
        ensemble = ensemble_verdict(probs_list, class_lists[0], min_conf)
    return out, ensemble


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def model_view(data: bytes, invert: bool, pad_square: bool) -> Image.Image:
    """What the network really receives after resize / invert / grayscale."""
    _, meta, _ = next(iter(state["models"].values()))
    x = preprocess_image(io.BytesIO(data), meta, invert, pad_square)
    img = (denormalize(x, meta["mean"], meta["std"])[0] * 255).byte().permute(1, 2, 0).numpy()
    pil = Image.fromarray(img[:, :, 0], "L") if img.shape[2] == 1 else Image.fromarray(img, "RGB")
    return pil.resize((160, 160), Image.NEAREST)


# --------------------------------------------------------------------------- HTML
CSS = """
body{font-family:system-ui,Segoe UI,Arial,sans-serif;background:#0f1115;color:#e6e6e6;margin:0;padding:24px}
.wrap{max-width:1000px;margin:auto} h1{margin:0 0 4px} .sub{color:#9aa0a6;margin-bottom:20px}
.card{background:#181b22;border:1px solid #2a2f3a;border-radius:12px;padding:18px;margin-bottom:18px}
label{display:block;margin:6px 0} input[type=file]{margin:8px 0}
button{background:#3b82f6;color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:15px;cursor:pointer}
button:hover{background:#2563eb} .tip{color:#9aa0a6;font-size:13px;line-height:1.5}
.imgs{display:flex;gap:18px;flex-wrap:wrap;margin-bottom:12px}
.imgs figure{margin:0;text-align:center;font-size:12px;color:#9aa0a6}
.imgs img{display:block;border-radius:8px;border:1px solid #2a2f3a;margin-bottom:4px;max-width:280px;max-height:200px}
.models{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.m{background:#10131a;border:1px solid #2a2f3a;border-radius:10px;padding:12px}
.m h4{margin:0 0 8px;font-size:13px;word-break:break-all;color:#cbd5e1}
.row{display:grid;grid-template-columns:110px 1fr 52px;gap:8px;align-items:center;font-size:13px;margin:4px 0}
.bar{background:#222733;border-radius:4px;height:10px}.fill{background:#3b82f6;height:10px;border-radius:4px}
.top .fill{background:#22c55e} .verdict{margin:8px 0 14px;font-size:15px;padding:10px 14px;border-radius:8px}
.sure{background:#10281a;border:1px solid #166534}.unsure{background:#2e2410;border:1px solid #a16207}
.err{background:#3b1d1d;border:1px solid #7f1d1d;color:#fecaca;padding:10px 14px;border-radius:8px;margin-bottom:14px}
"""


def render_page(results_html: str = "", error: str = "") -> str:
    boxes = "".join(
        f'<label><input type="checkbox" name="runs" value="{html.escape(n)}" checked> {html.escape(n)}</label>'
        for n in state["models"])
    err = f'<div class="err">{html.escape(error)}</div>' if error else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Product Classifier</title>
<style>{CSS}</style></head><body><div class="wrap">
<h1>Product Classifier</h1><div class="sub">Upload images and see what each trained model predicts.</div>{err}
<form class="card" method="post" action="/" enctype="multipart/form-data">
<b>1. Images</b><br><input type="file" name="files" accept="image/*" multiple required>
<div style="margin-top:10px"><b>2. Models to use</b>{boxes}</div>
<div style="margin-top:10px"><b>3. Options</b>
<label><input type="checkbox" name="invert"> Invert light/dark (tick for photos on a WHITE background)</label>
<label><input type="checkbox" name="pad_square" checked> Pad to square (keeps the aspect ratio of non-square photos)</label>
<label>Top-k predictions: <input type="number" name="top_k" value="3" min="1" max="10" style="width:60px"></label>
<label>"Not sure" threshold (%): <input type="number" name="min_conf" value="60" min="0" max="100" style="width:70px">
 &nbsp;<span class="tip">the answer is flagged NOT SURE below this averaged confidence, or when the models disagree</span></label></div>
<p class="tip">Fashion-MNIST models only know 10 classes (T-shirt, trouser, pullover, dress, coat, sandal, shirt,
sneaker, bag, ankle boot). They must answer with one of them, so watches, phones and other objects often get
the closest-looking class (often "Bag"). Watch for the NOT SURE banner. Use one item per photo, centred, with a plain background. Check
"What the model sees" in the results to verify your image looks like the training data.</p>
<button type="submit">Classify</button></form>{results_html}
<p class="tip">API docs: <a style="color:#60a5fa" href="/docs">/docs</a></p></div></body></html>"""


def result_card(filename, data, results, ensemble, invert, pad_square) -> str:
    orig = Image.open(io.BytesIO(data)).convert("RGB")
    orig.thumbnail((300, 300))
    view = model_view(data, invert, pad_square)
    if ensemble is None:
        banner = '<div class="verdict unsure">Models use different class lists, so no combined verdict.</div>'
    elif ensemble["sure"]:
        banner = (f'<div class="verdict sure">Verdict: <b>{html.escape(ensemble["label"])}</b> '
                  f'(average confidence {ensemble["confidence"]:.1%}, '
                  f'{ensemble["agree"]}/{ensemble["n_models"]} models agree)</div>')
    else:
        banner = (f'<div class="verdict unsure"><b>NOT SURE.</b> Closest guess: '
                  f'{html.escape(ensemble["label"])} (average confidence {ensemble["confidence"]:.1%}, '
                  f'{ensemble["agree"]}/{ensemble["n_models"]} models agree). '
                  f'This may be an item the models were never trained on.</div>')
    cols = ""
    for r in results:
        rows = ""
        for i, p in enumerate(r["predictions"]):
            rows += (f'<div class="row {"top" if i == 0 else ""}"><span>{html.escape(p["class"])}</span>'
                     f'<div class="bar"><div class="fill" style="width:{p["confidence"] * 100:.1f}%"></div></div>'
                     f'<span>{p["confidence"]:.1%}</span></div>')
        cols += f'<div class="m"><h4>{html.escape(r["run"])}</h4>{rows}</div>'
    return (f'<div class="card"><b>{html.escape(filename)}</b>{banner}'
            f'<div class="imgs"><figure><img src="{to_data_uri(orig)}">your image</figure>'
            f'<figure><img src="{to_data_uri(view)}">what the model sees</figure></div>'
            f'<div class="models">{cols}</div></div>')


# --------------------------------------------------------------------------- routes
@app.get("/", response_class=HTMLResponse)
def home():
    return render_page()


@app.post("/", response_class=HTMLResponse)
async def classify_form(files: List[UploadFile] = File(...), runs: List[str] = Form(default=[]),
                        invert: bool = Form(False), pad_square: bool = Form(False), top_k: int = Form(3),
                        min_conf: float = Form(60.0)):
    cards, errors = "", []
    for f in files:
        data = await f.read()
        try:
            check_image(data, f.filename)
            results, ensemble = run_models(data, runs, max(1, min(top_k, 10)), invert, pad_square,
                                           min_conf / 100)
            cards += result_card(f.filename, data, results, ensemble, invert, pad_square)
        except HTTPException as e:
            errors.append(e.detail)
    return render_page(cards, " ".join(errors))


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3,
                  run: Optional[List[str]] = Query(None, description="run name(s); default: all loaded"),
                  invert: bool = False, pad_square: bool = False, min_conf: float = 0.6):
    data = await file.read()
    check_image(data, file.filename)
    results, ensemble = run_models(data, run, max(1, min(top_k, 10)), invert, pad_square, min_conf)
    return {"filename": file.filename, "invert": invert, "pad_square": pad_square,
            "ensemble": ensemble, "results": results}


@app.get("/models")
def models():
    return {"models": list(state["models"]), "device": str(state["device"])}


@app.get("/classes")
def classes():
    return {"classes": next(iter(state["models"].values()))[2]}


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(state["models"]), "device": str(state["device"])}
