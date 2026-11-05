# Week 4: Custom Model Training, Fine-Tuning & Optimization

Goal: move from pretrained inference to custom model development. The project is a **parking-spot occupancy classifier** (`free` vs `busy`) trained on cropped images of single parking spots from two camera angles (A and B).

## 1. Dataset

| Item | Value |
|---|---|
| Images | 12,584 crops (8,712 train / 1,936 val / 1,936 test) |
| Classes | `free`, `busy` (folder name = label) |
| Cameras | A and B (two angles of the same lot), balanced in every split |
| Sampling | ~121 frames per spot (one frame every 5 minutes, 08:00-18:00, two days) |
| Split | **By parking spot**: ~72 spots train, 16 val, 16 test. No spot appears in more than one split, so the test score measures generalisation to unseen spots, not memorised frames |

Dataset preparation lives in `scripts/` (`prepare_dataset.py`, `check_balance.py`, `split_dataset.py`); the split is stored in `manifests/{train,validation,test}.csv`. `scripts/train_cls.py` turns the manifests into `data/yolo_cls/{train,val,test}/{free,busy}/`.

**Why classification and not detection.** The images are already single-spot crops, so there is nothing to localise and no bounding boxes exist. Annotating 12k images by hand was not practical either. Classification answers the actual question ("is this spot taken?") directly. A COCO-pseudo-labelling detection pipeline is included (`prepare_yolo_auto.py`, `train_yolo.py`) but was not used for the reported results. mAP is a detection metric and is therefore not reported; precision, recall, F1 and the confusion matrix are used instead.

## 2. Training (YOLOv8n-cls)

Run on a Google Colab T4 GPU (~40 s per epoch; a laptop CPU took 5+ minutes per epoch).

| Setting | Value |
|---|---|
| Model | `yolov8n-cls.pt` (ImageNet-pretrained), head replaced by a 2-class layer |
| Epochs / batch / image size | 10 / 64 / 224 |
| Optimizer / learning rate | AdamW, lr chosen by Ultralytics `optimizer=auto` (~0.0017) |
| Augmentation | HSV (h 0.015, s 0.6, v 0.4), rotation 5 deg, translate 0.1, scale 0.3, horizontal flip 0.5, random erasing 0.2 |
| Checkpoints | `best.pt` (best validation accuracy) and `last.pt` |
| Early stopping | `patience=8` |

```bash
python scripts/train_cls.py --epochs 10 --batch 64 --device 0
```

## 3. Evaluation

Positive class = `busy`. FP = free spot predicted busy, FN = busy spot predicted free.

| Split | Accuracy |
|---|---|
| Train | 99.45% |
| Validation | 97.88% |
| **Test** | **97.26%** |

Test confusion matrix and metrics (`reports/metrics_test.json`):

| | predicted busy | predicted free |
|---|---|---|
| **true busy** | TP = 1197 | FN = 34 |
| **true free** | FP = 19 | TN = 686 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| busy | 0.984 | 0.972 | 0.978 |
| free | 0.953 | 0.973 | 0.963 |
| macro avg | 0.969 | 0.973 | 0.971 |

False-positive rate 2.70%, false-negative rate 2.76%. The small train/test gap (99.5% vs 97.3%) and the near-identical val/test scores show the model is not badly overfitting.

| Camera | Test accuracy |
|---|---|
| A | 99.59% |
| B | 94.94% |

## 4. Error analysis

Errors are concentrated in a handful of spots, almost all on camera B. In the test set, 85% of the 53 errors come from three spots; in validation, 90% of 41 errors come from three spots. Many errors are made with >99% confidence, which points at the data rather than at random model noise. Inspecting the misclassified crops (`reports/errors/`) showed:

1. **False negatives from occlusion (test spot B5, 31 errors).** A car is parked there all day but is hidden behind trees; the crop shows only foliage, so predicting `free` is what a human would do too.
2. **False positives from neighbouring cars (val spots B32/B35, test spot B33).** The crop of a genuinely free spot is dominated by the side of an adjacent parked car, so the `busy` prediction is reasonable and the label/crop is the problem.
3. **A few genuine model errors (test spot A1, 3 errors).** A dark car in low early-morning light.

Dropping the occluded spot B5 raises test accuracy to 98.90% (1,815 images). **This is a post-hoc, error-driven exclusion and is shown only to illustrate the effect of label/crop noise; the headline numbers above are the raw ones.** Likewise, excluding val spots B32 and B35 gives 99.47%.

Suggested improvements: relabel or remove ambiguous crops, tighter spot crops, more brightness augmentation for dawn/dusk, and more camera-B training data with occlusion.

```bash
python scripts/evaluate_cls.py --split test --exclude-spots B5
python scripts/metrics_report.py --split test
```

## 5. Transfer learning experiment

Same architecture, data, optimizer and 10 epochs; only the training strategy differs (`scripts/transfer_learning.py`). One run per mode, seed 42.

| Mode | What it does | Val acc | Test acc | Time |
|---|---|---|---|---|
| scratch | random weights, no pretraining | 94.9% | 92.7% | 8.0 min |
| frozen (feature extraction) | pretrained backbone frozen (layers 0-8), only the new head trains | 96.5% | 95.0% | 7.7 min |
| finetune | pretrained, all layers train | 97.5% | **97.3%** | 8.0 min |
| staged | 3 epochs frozen, then 7 epochs unfrozen at lr 0.0005 | 96.6% | 96.5% | 8.0 min |

Concepts demonstrated:
- **Pretrained backbone:** ImageNet features (edges, textures, car-like shapes) transfer to parking crops; starting from them beat random initialisation by ~4.6 points on test.
- **Replacing the head:** the 1000-class ImageNet layer is replaced by a 2-class layer (`Overriding model.yaml nc=1000 with nc=2`).
- **Freezing:** `freeze=9` stops updates to layers 0-8; it uses less GPU memory (0.5 GB vs 0.8 GB) but cannot adapt features to this domain and scored lower than full fine-tuning.
- **Fine-tuning:** unfreezing everything gave the best test score. Staged unfreezing did not improve on it here.

Caveat: each mode was run once, and the finetune/staged gap (~0.8 points, about 15 images) is within the run-to-run noise we saw in validation accuracy, so only the scratch vs pretrained gap should be read as clear. Training time did not drop for the frozen model because the Colab runs were bottlenecked by data loading, not by the backward pass.

## 6. Limitations

- Labels and crops are noisy for a few spots (occlusion, neighbouring cars); accuracy numbers inherit that noise.
- Only two days and two camera angles; lighting/weather variety is limited.
- Single run per experiment, no confidence intervals.
- The model classifies a pre-cropped spot; it does not find spots in a full frame.

## 7. Reproduce

```bash
pip install ultralytics pandas tabulate
python scripts/train_cls.py --epochs 10 --batch 64 --device 0        # build dataset + train
python scripts/evaluate_cls.py --split test                          # per-camera / per-spot accuracy
python scripts/metrics_report.py --split test                        # precision/recall/F1, error report
python scripts/transfer_learning.py --device 0                       # scratch / frozen / finetune / staged
```


Smart Parking — Complete AI Workflow
1. Pretrained YOLO Model

ImageNet knowledge


2. Fine-Tuning

Parking dataset par training


3. PEFT (Optional)

Adapters / LoRA / QLoRA


4. Model Optimization

FP16 / Quantization


5. Model Export

ONNX / TensorRT


6. Performance Testing

Batch inference / Latency / Throughput


7. Production Deployment

Real-time parking occupancy predictions