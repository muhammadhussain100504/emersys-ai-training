# Performance Report: `simple_cnn_adamw_lr0.001_bs64`

## Setup
| Item | Value |
|---|---|
| Dataset | fashion_mnist (10 classes) |
| Split (train / val / test) | 51000 / 9000 / 10000 |
| Model | simple_cnn (288,170 parameters, pretrained=n/a) |
| Input | 32x32, 1 channel(s) |
| Optimizer / LR / scheduler | adamw / 0.001 / cosine |
| Batch size | 64 |
| Augmentation | True |
| Epochs run (best epoch) | 20 of 20 max (best: 20) |

## Results
| Metric | Value |
|---|---|
| Train accuracy (best epoch) | 0.9291 |
| Validation accuracy | 0.9382 |
| **Test accuracy** | **0.9312** |
| Test macro F1 | 0.9311 |
| Test loss | 0.1927 |

![Training curves](training_curves.png)

## Per-class performance (test set)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| T-shirt/top | 0.883 | 0.883 | 0.883 | 1000 |
| Trouser | 0.994 | 0.989 | 0.991 | 1000 |
| Pullover | 0.917 | 0.909 | 0.913 | 1000 |
| Dress | 0.934 | 0.920 | 0.927 | 1000 |
| Coat | 0.875 | 0.920 | 0.897 | 1000 |
| Sandal | 0.991 | 0.977 | 0.984 | 1000 |
| Shirt | 0.808 | 0.782 | 0.795 | 1000 |
| Sneaker | 0.943 | 0.984 | 0.963 | 1000 |
| Bag | 0.988 | 0.992 | 0.990 | 1000 |
| Ankle boot | 0.980 | 0.956 | 0.968 | 1000 |

![Confusion matrix](confusion_matrix.png)

### Most frequent confusions
- 94x: true **Shirt** predicted as **T-shirt/top**
- 84x: true **T-shirt/top** predicted as **Shirt**
- 59x: true **Shirt** predicted as **Coat**
- 42x: true **Coat** predicted as **Shirt**
- 39x: true **Dress** predicted as **Coat**

![Misclassified examples](misclassified.png)

## Analysis (auto-generated)
Train and validation accuracy are close and high: the model generalises well with little overfitting.

## My observations (fill in)
- What worked / what I changed between runs:
- Which classes are hardest and why (look at the confusion matrix and misclassified images):
- What I would try next:
