# Product Image Classifier: Full Project Guide

Week 2 deliverable (Deep Learning and CNN Foundations). This document explains what was built, why, which file does what, what was trained, how the models compare, what went wrong and what was learned.

---

## 1. Project summary

| Item | Value |
|---|---|
| Goal | Classify product images into categories |
| Dataset | Fashion-MNIST (70,000 grayscale 28x28 images, 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot) |
| Framework | PyTorch |
| Model used | `SimpleCNN`, a CNN written from scratch (about 288k parameters) |
| Models trained | 3 runs of the same CNN with different settings (see section 4) |
| Not used | ResNet-18 (out of scope; its run never finished and was removed) |
| Training | Google Colab (GPU), project stored on Google Drive |
| Testing | Local (VS Code): test-set evaluation, run comparison, custom images through a FastAPI web page |

Pipeline:

```
Images -> Preprocessing -> DataLoader -> CNN -> Training -> Validation -> Testing -> Inference
```

---

## 2. What each file does

| File | Role |
|---|---|
| `data.py` | Loads Fashion-MNIST (or a folder of images), builds the preprocessing and augmentation pipeline, makes the stratified train/validation/test split, and `preprocess_image()` for single images (options: `invert`, `pad_square`) |
| `models.py` | `SimpleCNN` (3 conv blocks, 32 -> 64 -> 128 channels, global average pooling, dropout, linear classifier) and `build_model()` |
| `engine.py` | `train_one_epoch()` (zero_grad, forward, loss, backward, step), `evaluate()` (no gradients), `predict()` |
| `utils.py` | Seeding, early stopping, checkpoint save/load, training-curve plot, helpers |
| `train.py` | Main training script: optimizers (SGD, Adam, AdamW), schedulers, early stopping, class weights, resume, TensorBoard logging, saves `best.pt` and `last.pt` |
| `evaluate.py` | Scores the best checkpoint on the **test set once**. Writes metrics, confusion matrix, misclassified images, per-class report and `REPORT.md` |
| `compare_runs.py` | Builds `results/comparison.md` and `comparison.png` from all evaluated runs |
| `infer.py` | Classifies images (files or folders) with one or several models from the command line |
| `api.py` | FastAPI app: web page to upload custom images and compare all models, plus a JSON `/predict` endpoint |
| `prepare_folder_dataset.py` | Builds a folder-per-class dataset of real product photos (watches, handbags, jackets...) from the Kaggle Fashion Product Images (Small) download |
| `smoke_test.py` | One-minute end-to-end self-test on synthetic images |
| `colab_runner.ipynb` | Step-by-step notebook used to train on Colab |
| `GUIDE.md` | Concept guide: the ideas behind each step |
| `README.md` | Quick start and commands |
| `requirements.txt`, `requirements-api.txt` | Dependencies (training/evaluation, web app) |
| `.gitignore` | Ignores `data/`, `runs/`, `last.pt`, caches |

Output folders:

| Folder | Contents |
|---|---|
| `checkpoints/<run>/best.pt` | Best weights (lowest validation loss) plus the preprocessing settings, so inference always matches training |
| `checkpoints/<run>/last.pt` | Latest state for resuming (git-ignored) |
| `results/<run>/` | `training_curves.png`, `history.json`, `args.json`, `metrics.json`, `classification_report.txt`, `confusion_matrix.png`, `misclassified.png`, `REPORT.md` |
| `results/comparison.md/.png` | Side-by-side comparison of all runs |
| `runs/` | TensorBoard logs (git-ignored) |
| `data/` | Downloaded Fashion-MNIST (git-ignored) |

---

## 3. What we did, in order

1. **Planned the week.** Wrote notes for all 8 tasks (neural network fundamentals, PyTorch, training loops, optimizers, CNNs, image classifier, augmentation, checkpoints).
2. **Task 1 from scratch.** Built a small neural network in NumPy (forward pass, backprop, gradient descent) and checked its gradients against PyTorch autograd.
3. **Chose the weekly project:** product classification.
4. **Built the pipeline** (files in section 2), and tested it end to end before training: train, resume from a checkpoint, evaluate, infer.
5. **Trained on Colab.** Uploaded the project to Google Drive, mounted Drive in Colab and trained the runs with `train.py`.
6. **Downloaded the project folder** from Drive to the local machine and opened it in VS Code.
7. **Cleaned up.** Removed the unfinished ResNet-18 folders.
8. **Evaluated** each run on the test set with `evaluate.py`.
9. **Compared** the runs with `compare_runs.py`.
10. **Tested custom images** through the FastAPI page (`api.py`).
11. **Documented and committed** the project to GitHub.

---

## 4. The models

All three use the same `SimpleCNN` architecture:

```
Input (1x32x32, grayscale)
 -> [Conv3x3 -> BatchNorm -> ReLU] x2 -> MaxPool   (32 channels)
 -> [Conv3x3 -> BatchNorm -> ReLU] x2 -> MaxPool   (64 channels)
 -> [Conv3x3 -> BatchNorm -> ReLU] x2 -> MaxPool   (128 channels)
 -> Global average pool -> Dropout(0.3) -> Linear(128 -> 10)
```

| Run name | What differs | Why we ran it |
|---|---|---|
| `simple_cnn_adamw_lr0.001_bs64` | AdamW, lr 1e-3, batch 64, cosine LR schedule, augmentation on | Baseline and recommended default |
| `simple_cnn_sgd` | SGD with momentum instead of AdamW (exact lr: see `results/simple_cnn_sgd/args.json`) | Does the optimizer matter? |
| `simple_cnn_no_aug` | Same as baseline but augmentation off (see `results/simple_cnn_no_aug/args.json`) | How much does augmentation help? |

Shared settings (verify against each run's `args.json`): 20 epochs maximum, early stopping on validation loss (patience 5), best checkpoint = lowest validation loss, 85/15 train/validation split of the official training set, official 10,000-image test set.

---

## 5. Results

### Training curves (baseline run)
Validation accuracy ends around 0.94 and training accuracy around 0.93. Validation sits slightly **above** training because training images are augmented and dropout is active, while validation images are clean. There is no overfitting. Loss was still decreasing slowly at epoch 20.

### Test-set comparison
Fill this in from `results/comparison.md` (created by `python compare_runs.py`):

| Run | Val acc | Test acc | Test macro F1 | Best epoch |
|---|---|---|---|---|
| simple_cnn_adamw_lr0.001_bs64 |  |  |  |  |
| simple_cnn_sgd |  |  |  |  |
| simple_cnn_no_aug |  |  |  |  |

### Custom-image check (one shoe photo on a white background, inverted)

| Model | Top prediction | Other predictions |
|---|---|---|
| adamw | Sneaker 54.2% | Sandal 45.0% |
| no_aug | Bag 36.1% (wrong, low confidence) | T-shirt/top 26.3%, Sneaker 9.5% |
| sgd | Sneaker 86.5% | Sandal 11.8% |

What this tells us:
- The "what the model sees" picture showed a small, blurry white-on-black shoe, so the inversion worked and the image looks reasonably like training data.
- The AdamW model splits its vote between Sneaker and Sandal: at 32x32 these two classes look alike.
- The no-augmentation model got it wrong with low confidence. This is consistent with augmentation making the model more robust to images that differ from the training set.
- This is **one photo**. It is a sanity check, not a measurement. A fair check needs 20 to 30 varied photos.

### Which model is best?
Decide in this order:
1. Highest **validation** accuracy (and low validation loss) among runs.
2. Confirm with the **test** accuracy and macro F1 in `comparison.md`. Differences under about 0.5% are noise.
3. Check robustness on custom photos.

Write the winner here after comparing: **Best model: ______ (test accuracy ____, macro F1 ____)**

---

## 6. Mistakes, problems and lessons

| What happened | Why it matters | Lesson |
|---|---|---|
| The ResNet-18 Colab cell never executed, leaving empty TensorBoard folders and a partial checkpoint | Looked like a finished run but had no results | After each run, confirm the `results/<run>/` folder has curves and history. Scope decision: use only the simple CNN and delete leftovers |
| The downloaded project folder showed only 2 of the code files, and the folder lives in OneDrive | Files can be online-only placeholders or missing | Run `ls` before running anything. Use Git as the source of truth, not file sync |
| New `api.py` was delivered without the updated `infer.py` and `data.py` | The new API calls functions and options that only exist in the new versions | Update related files together (use the update zip) and commit often |
| Trained several runs before evaluating any | Training curves are not the final score | Evaluate every run on the test set, then compare. Never choose settings by looking at the test set |
| Expecting a Fashion-MNIST model to handle any photo | The dataset is tiny grayscale thumbnails of centred items on black | Models only work on data that looks like their training data. This is called **domain shift** |
| Watches, phones and other unknown items were all predicted as "Bag" | A softmax model must pick one of its 10 classes, and Bag is the most varied class, so it becomes the catch-all | Add a NOT SURE rule (confidence threshold + model agreement, built into `api.py` and `infer.py`) and, for a real fix, train on the categories you need with `prepare_folder_dataset.py` |
| Task 1: one random seed got stuck at loss 0.35 on XOR | Shows initial weights matter | Seed and repeat experiments before drawing conclusions |

---

## 7. How to run everything (cheat sheet, Git Bash, from `product-classifier/`)

```bash
pip install -r requirements.txt -r requirements-api.txt

# train (normally done on Colab)
python train.py --dataset fashion_mnist --model simple_cnn --epochs 20

# evaluate every run on the test set, then compare
for d in checkpoints/*/; do python evaluate.py --run-name "$(basename "$d")" --num-workers 0; done
python compare_runs.py

# classify images from the command line (several models at once)
python infer.py --run-name simple_cnn_adamw_lr0.001_bs64 simple_cnn_sgd simple_cnn_no_aug --images my_images/ --invert --pad-square

# web page for custom images
uvicorn api:app --reload          # open http://127.0.0.1:8000

# TensorBoard
tensorboard --logdir runs         # open http://localhost:6006
```

---

## 8. Limitations and next steps

- **Limitation:** 10 fixed classes, 28x28 grayscale, studio-style items. The model always picks one of the 10 classes, even for things that are not in them, and it is unreliable on cluttered colour photos.
- **Next (quick wins):** auto-crop the object before resizing (product photos have a lot of empty margin), test on 20 to 30 varied photos, train longer (30 epochs) or add a small learning-rate sweep.
- **Unknown objects:** the web page and `infer.py` now report NOT SURE when the average confidence is low or the models disagree. This is only a partial fix; see the next point.
- **Next (realistic product classifier):** collect your own folder-per-class product images and train with `--dataset folder`. Use `--class-weights` if classes are imbalanced, then evaluate and compare the same way.
- **Next (robustness):** add an "unknown" threshold on prediction confidence so low-confidence answers are flagged.

---

## 9. Two-minute explanation (for the assessment)

"I built a PyTorch image classification pipeline for product images. Data is loaded with a stratified train/validation/test split, with augmentation on training data only. The model is a CNN built from scratch with three convolution blocks, batch normalisation, global average pooling and dropout. I trained three variants on Colab (AdamW, SGD and no augmentation) with a cosine learning-rate schedule, early stopping and checkpointing, and tracked everything in TensorBoard. I selected the best checkpoint by validation loss, then evaluated each run once on the test set and compared accuracy, macro F1 and confusion matrices. Finally I wrapped the models in a FastAPI app to test custom images, and found that the models are limited by the dataset: they work on Fashion-MNIST-style items but are unreliable on ordinary photos, which is why the next step would be training on real product images."
