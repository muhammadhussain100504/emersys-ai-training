# Step-by-Step Guide: Building the Product Classifier

Read this top to bottom once, then run the steps. Each step says **what** we do, **why**, and **where** in the code.

---

## Step 0 — Understand the problem

**Goal:** given a photo of a product, predict its category (shoes, bags, watches...).
This is *multi-class image classification*: one image in, one label out, among N classes.

The model never sees the test images while learning. That is how we measure whether it works on *new* products.

---

## Step 1 — Set up Colab and the project

1. Colab → Runtime → Change runtime type → **T4 GPU**.
2. Run `colab_runner.ipynb` cell by cell (it uploads the project zip and installs requirements).
3. Run `python smoke_test.py`. If it prints `SMOKE TEST PASSED`, the whole pipeline works in your environment.

**Why a smoke test first?** Finding a bug after a 30-minute training run is painful. A one-minute test on fake data catches installation and wiring problems early.

---

## Step 2 — Get the data (`data.py`)

Two options:

- **`fashion_mnist`** (default): downloads automatically. 70,000 grayscale images of clothing, shoes and bags in 10 classes. Use it to validate the pipeline and get a first result.
- **`folder`** (your products): one folder per class. `torchvision.datasets.ImageFolder` reads the folder names as class labels.

**The three-way split** (inside `get_dataloaders`):

| Split | Used for | Rule |
|---|---|---|
| Train (70%) | Learning the weights | Model sees it every epoch |
| Validation (15%) | Choosing settings, early stopping, picking the best checkpoint | Checked after every epoch |
| Test (15%) | Final honest score | Used **once**, by `evaluate.py` |

We split with `train_test_split(..., stratify=targets)` so every class appears in each split in the same proportion. Using the same `seed` gives the same split every time, so `evaluate.py` can recreate the test set exactly.

**Common trap — data leakage:** if the same product photo (or near-duplicate) ends up in both train and test, your test score is fake. With your own data, remove duplicates before splitting.

---

## Step 3 — Preprocessing and augmentation (`build_transform` in `data.py`)

Neural networks need tensors of a fixed size with sensible numeric ranges.

**Always applied (train, validation, test, inference):**
1. `Resize` to `img_size x img_size`.
2. `ToTensor`: pixels 0-255 → floats 0-1, layout `(C, H, W)`.
3. `Normalize(mean, std)`: centres values around 0, which makes optimisation faster and more stable.

**Training only (augmentation):** `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(10)`, `ColorJitter`. Each epoch the model sees slightly different versions of every image, which reduces overfitting.

**Why not augment validation/test?** They must be deterministic. Otherwise your scores would change randomly between runs.

**Think about your products:** horizontal flips are fine for shoes or bags, but wrong for anything with text or logos where mirroring changes meaning. Disable with `--no-augment` or edit the transform list.

TensorBoard shows a grid of augmented training images (tab **Images**) so you can verify the augmentation looks sensible.

---

## Step 4 — The model (`models.py`)

### Option A: `SimpleCNN` (built from scratch)

```
Input (C x H x W)
 → [Conv3x3 → BatchNorm → ReLU] x2 → MaxPool   (32 channels)
 → [Conv3x3 → BatchNorm → ReLU] x2 → MaxPool   (64 channels)
 → [Conv3x3 → BatchNorm → ReLU] x2 → MaxPool   (128 channels)
 → Global average pool → Dropout → Linear → N logits
```

- **Convolution + kernels:** small 3x3 filters slide over the image to detect patterns. Early layers find edges and colours; deeper layers find shapes and parts.
- **Padding=1** keeps height/width unchanged by the convolution; **MaxPool(2)** halves them. Stride is the step size of the filter (the default of 1 here).
- **Channels grow (32→64→128) while the spatial size shrinks**: the network trades "where" for "what".
- **BatchNorm** stabilises training. **Dropout** randomly switches off units during training to fight overfitting.
- **Global average pooling** turns the final feature maps into a single vector, so the same model works for any image size.
- The output is **logits** (raw scores), not probabilities. `CrossEntropyLoss` applies softmax internally, so we do not add it.

### Option B: `resnet18` (transfer learning)

A network already trained on ImageNet (1.2M images) has learned general visual features. We replace its last layer with a new one for our classes and fine-tune. This usually beats a from-scratch CNN when you have few images.

- `--freeze-backbone`: train only the new final layer (fast, good when data is tiny).
- Use a smaller learning rate (`--lr 3e-4`), because the pretrained weights are already good.
- For Fashion-MNIST, grayscale images are converted to 3 channels automatically.

---

## Step 5 — The training loop (`engine.py`)

For every batch the model does five things:

```python
optimizer.zero_grad()      # 1. clear old gradients
logits = model(x)          # 2. forward pass
loss = criterion(logits, y)# 3. how wrong are we?
loss.backward()            # 4. backpropagation: gradient of loss w.r.t. every weight
optimizer.step()           # 5. gradient descent: nudge the weights
```

This is exactly what you did by hand in Task 1, just automated.

- `model.train()` vs `model.eval()`: dropout and batchnorm behave differently. Forgetting `eval()` during validation gives noisy, wrong scores.
- `@torch.no_grad()` in `evaluate`: no gradients are needed, so it is faster and uses less memory.
- Loss and accuracy are averaged over the whole dataset (weighted by batch size), so the final batch being smaller does not distort the numbers.

---

## Step 6 — Optimisers and training controls (`train.py`)

| Setting | Flag | Meaning |
|---|---|---|
| Optimizer | `--optimizer sgd/adam/adamw` | How gradients become weight updates. AdamW is the best default |
| Learning rate | `--lr` | Step size. The single most important setting |
| Batch size | `--batch-size` | Images per update. 32-128 typical |
| Epochs | `--epochs` | Max passes over the training data |
| Scheduler | `--scheduler cosine/step/plateau/none` | Lowers the learning rate over time to settle into a good minimum |
| Early stopping | `--patience 5` | Stop when validation loss has not improved for 5 epochs |
| Class weights | `--class-weights` | Penalise mistakes on rare classes more (for imbalanced data) |

**Checkpoints:** every epoch `last.pt` is saved (weights + optimizer + scheduler + epoch + history). Whenever validation loss improves, `best.pt` is saved. At the end, you evaluate `best.pt`, not the last epoch, because the last epoch may be slightly overfit.

**Resume after a Colab disconnect:**
```bash
python train.py <same args> --run-name my_run --resume checkpoints/my_run/last.pt
```
Keep checkpoints on Google Drive (see the notebook) so a disconnect does not lose them.

---

## Step 7 — Read the training curves

Open `results/<run>/training_curves.png` (also TensorBoard).

| What you see | Meaning | What to try |
|---|---|---|
| Train and val both improve, close together | Healthy | Train longer or a bigger model if accuracy is still low |
| Train improves, val flattens or worsens | **Overfitting** | More augmentation, more dropout/weight decay, more data, early stopping |
| Both stuck at a poor value | **Underfitting** | Higher LR, bigger model, transfer learning, more epochs |
| Loss jumps wildly or becomes NaN | LR too high | Reduce `--lr` by 3-10x |

---

## Step 8 — Final test and the report (`evaluate.py`)

```bash
python evaluate.py --run-name <run_name>
```

Loads `best.pt`, scores the **test set once**, and writes:

- **Accuracy:** fraction correct. Can mislead if classes are imbalanced.
- **Precision / recall / F1 per class:** precision = "when I predict shoes, how often is it right?"; recall = "of all real shoes, how many did I find?"; F1 combines them. **Macro F1** averages classes equally.
- **Confusion matrix:** rows = true class, columns = predicted. Off-diagonal cells show which classes get mixed up (for example shirt vs T-shirt).
- **Misclassified images:** look at them. Often the "errors" are ambiguous or mislabelled images, which is useful to report.
- **`REPORT.md`:** all of the above assembled into the performance report. Fill in the "My observations" section yourself.

---

## Step 9 — Inference (`infer.py`)

```bash
python infer.py --run-name <run_name> --images photo1.jpg photo2.jpg --top-k 3 --save-viz preds.png
```

It rebuilds the model from the checkpoint, applies the same validation preprocessing (stored in the checkpoint), and prints the top-k classes with probabilities (softmax of the logits).

Remember: a model can only predict classes it was trained on, and it is only trustworthy on images that look like its training data. A low top-1 probability means "unsure".

---

## Step 10 — Experiments (do at least 3)

Run each, then compare in TensorBoard and write conclusions in `REPORT.md`:

1. Baseline `simple_cnn` (AdamW, cosine, augmentation on)
2. Same with `--no-augment`
3. `--optimizer sgd --lr 0.01`
4. `--model resnet18 --lr 3e-4`

Change **one thing at a time**, otherwise you cannot tell what caused the difference. Use meaningful `--run-name` values.

---

## Step 11 — Submit

```bash
git add .
git commit -m "Week 2: product classifier pipeline, CNN, training curves, checkpoints, report"
git push
```

Deliverable checklist: training pipeline (`train.py`, `engine.py`), CNN (`models.py`), graphs (`results/*/training_curves.png`), checkpoints (`checkpoints/*/best.pt`), inference script (`infer.py`), report (`results/*/REPORT.md`).

---

## Questions you may be asked (practise answering in your own words)

1. Why do we need separate train, validation and test sets?
2. What do convolution, pooling, padding and stride each do?
3. Why use `model.eval()` and `torch.no_grad()` during validation?
4. Why is `best.pt` not simply the last epoch?
5. What is overfitting and how did you detect and reduce it here?
6. Why must inference use the same normalisation as training?
7. When would transfer learning beat training from scratch?
8. Accuracy is 95%, but one class has recall 40%. What does that tell you?

## Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| `CUDA out of memory` | Lower `--batch-size` or `--img-size` |
| Training extremely slow | Runtime is CPU. Switch Colab to a GPU runtime |
| `The least populated class has only 1 member` | A class has too few images for stratified splitting. Add images or drop the class |
| Val accuracy stuck near 1/N_classes | LR too high/low, or labels/folders wrong |
| Test accuracy much lower than val | Duplicates between train/val, or a tiny test set; check class counts |
| `FileNotFoundError ... best.pt` | Use the exact `--run-name` printed at the end of training |
| Colab disconnected | Resume with `--resume .../last.pt` (checkpoints on Drive) |
