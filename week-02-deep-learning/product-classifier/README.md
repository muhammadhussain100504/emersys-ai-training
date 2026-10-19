# Product Image Classifier (Week 2 Project)

A complete PyTorch pipeline that classifies product images into categories:

```
Images → Preprocessing → DataLoader → CNN → Training → Validation → Testing → Inference
```

It covers every Week 2 deliverable: training pipeline, CNN model, training/validation graphs,
saved checkpoints, inference script and an auto-generated performance report.

## Project structure

| File | Purpose |
|---|---|
| `data.py` | Datasets, preprocessing, augmentation, stratified train/val/test split |
| `models.py` | `SimpleCNN` (from scratch) and `resnet18` (transfer learning) |
| `engine.py` | Training loop, validation/testing loop, prediction helper |
| `utils.py` | Seeding, early stopping, checkpoints, plotting helpers |
| `train.py` | Main training script (optimizers, schedulers, early stopping, TensorBoard, resume) |
| `evaluate.py` | Test-set evaluation → metrics, confusion matrix, misclassified images, `REPORT.md` |
| `infer.py` | Classify new images |
| `api.py` | FastAPI service: `/health`, `/classes`, `/predict` (upload an image, get top-k) |
| `compare_runs.py` | Table + chart comparing every evaluated run (`results/comparison.md/.png`) |
| `prepare_folder_dataset.py` | Builds a folder-per-class dataset from the Kaggle Fashion Product Images (Small) download |
| `smoke_test.py` | 1-minute end-to-end check with synthetic images (no download) |
| `colab_runner.ipynb` | Step-by-step Colab notebook that runs everything |
| `GUIDE.md` | Beginning-to-end explanation of the project, step by step |

## Quick start (Google Colab)

1. Runtime → Change runtime type → **T4 GPU**.
2. Upload `colab_runner.ipynb` to Colab and run it top to bottom (it asks you to upload the project zip).

## Quick start (local)

```bash
pip install -r requirements.txt
python smoke_test.py                                   # verify the setup
python train.py --dataset fashion_mnist --epochs 15    # baseline run (auto-downloads data)
python evaluate.py --run-name simple_cnn_adamw_lr0.001_bs64
python infer.py --run-name simple_cnn_adamw_lr0.001_bs64 --images some_image.png
tensorboard --logdir runs
```

## Using your own product images

Arrange images one folder per class (any number of classes, at least ~30 images per class is sensible):

```
products/
├── shoes/    *.jpg
├── bags/     *.jpg
└── watches/  *.jpg
```

```bash
python train.py --dataset folder --data-dir products --model simple_cnn --img-size 64 --class-weights
python train.py --dataset folder --data-dir products --model resnet18 --img-size 128 --lr 3e-4
```

The split is stratified 70/15/15 (train/val/test) and reproducible through `--seed`.

## Experiments to run (for the report)

| Run | Command (add dataset flags) | Question it answers |
|---|---|---|
| Baseline | `--model simple_cnn` | What does a from-scratch CNN achieve? |
| No augmentation | `--no-augment` | How much does augmentation help? |
| Optimizers | `--optimizer sgd --lr 0.01` / `adam` / `adamw` | Which optimizer converges best? |
| Scheduler | `--scheduler none` / `cosine` / `plateau` | Does decaying the LR help? |
| Transfer learning | `--model resnet18 --lr 3e-4` | Does a pretrained model beat the scratch CNN? |
| Frozen backbone | `--model resnet18 --freeze-backbone` | How good are pretrained features alone? |

Compare them side by side in TensorBoard (`tensorboard --logdir runs`).

## Outputs

```
checkpoints/<run>/best.pt     best weights (lowest validation loss) + preprocessing info
checkpoints/<run>/last.pt     latest state, used by --resume (git-ignored)
runs/<run>/                   TensorBoard logs
results/<run>/
├── training_curves.png       loss / accuracy / learning-rate curves
├── history.json, args.json   raw numbers and the exact settings used
├── metrics.json              test accuracy, macro F1, ...
├── classification_report.txt per-class precision / recall / F1
├── confusion_matrix.png
├── misclassified.png
└── REPORT.md                 the performance report
```

## Evaluate all runs and compare

```bash
for d in checkpoints/*/; do python evaluate.py --run-name "$(basename "$d")"; done
python compare_runs.py
```

## Test on your own images

```bash
# one image, one model
python infer.py --run-name <run_name> --images my_photo.jpg
# several models on a whole folder of images, with a picture of the results
python infer.py --run-name <run_a> <run_b> <run_c> --images my_images/ --save-viz my_preds.png
```
Fashion-MNIST models expect a single item, centred, **light on a dark background**, 28x28 grayscale.
For ordinary photos use `--invert` (white-background photo) and `--pad-square` (non-square photo).
Models trained on a folder dataset need neither flag: they were trained on normal photos.

## Test custom images in the browser (FastAPI)

```bash
pip install -r requirements-api.txt
uvicorn api:app --reload
```
Open http://127.0.0.1:8000, upload one or more images, tick the models to compare and press Classify.
You get your image, **what the model actually sees** (after resize / invert / grayscale), top-k bars for every
model, and whether the models agree. No JavaScript is involved: it is a plain HTML form served by FastAPI.

Settings (environment variables, optional; Git Bash syntax):
```bash
RUNS=simple_cnn_adamw_lr0.001_bs64,simple_cnn_sgd uvicorn api:app --reload   # only these models
MODEL_ARCH=all uvicorn api:app --reload                                       # include resnet18 runs too
```
By default it loads every `checkpoints/*/best.pt` that is a `simple_cnn`.

JSON API (also at http://127.0.0.1:8000/docs):
`curl -X POST "http://127.0.0.1:8000/predict?top_k=3&invert=true" -F "file=@photo.jpg"`

## Why unknown objects get predicted as "Bag" (and what to do)

A softmax classifier must answer with one of its classes. A Fashion-MNIST model has never seen a watch or a
phone, so it picks the closest-looking known class, and "Bag" (the most varied class: rectangles, handles, blobs)
becomes the default. Two layers of fix:

1. **Flag it (built in).** `api.py` and `infer.py` average the models' probabilities and report **NOT SURE**
   when the average confidence is below `--min-conf` (default 60%) or the models disagree. This reduces wrong
   answers but cannot remove them: networks are sometimes confidently wrong on unfamiliar objects.
2. **Teach it (the real fix).** Train on images of the categories you actually care about:
   `python prepare_folder_dataset.py --src <kaggle download> --list`, pick categories, then
   `python train.py --dataset folder --data-dir products --img-size 64 --class-weights`.
   Add an extra folder (for example `other/` with random objects) so the model can learn "none of these".

## Notes

- The model checkpoint stores the preprocessing settings, so `infer.py` always applies exactly the same
  resize/normalization as training.
- Fashion-MNIST is a *pipeline check* dataset (28x28 grayscale, white items on black). A model trained on it
  will not recognise ordinary colour photos; use your own folder dataset for a realistic product classifier.
- The test set is only touched by `evaluate.py`; never tune hyperparameters on it.
