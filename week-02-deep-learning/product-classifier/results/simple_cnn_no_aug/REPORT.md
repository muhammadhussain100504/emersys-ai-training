# Performance Report: `simple_cnn_no_aug`

## Setup
| Item | Value |
|---|---|
| Dataset | fashion_mnist (10 classes) |
| Split (train / val / test) | 51000 / 9000 / 10000 |
| Model | simple_cnn (288,170 parameters, pretrained=n/a) |
| Input | 32x32, 1 channel(s) |
| Optimizer / LR / scheduler | adamw / 0.001 / cosine |
| Batch size | 64 |
| Augmentation | False |
| Epochs run (best epoch) | 8 of 20 max (best: 8) |

## Results
| Metric | Value |
|---|---|
| Train accuracy (best epoch) | 0.9476 |
| Validation accuracy | 0.9351 |
| **Test accuracy** | **0.9294** |
| Test macro F1 | 0.9290 |
| Test loss | 0.2037 |

![Training curves](training_curves.png)

## Per-class performance (test set)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| T-shirt/top | 0.877 | 0.883 | 0.880 | 1000 |
| Trouser | 0.985 | 0.993 | 0.989 | 1000 |
| Pullover | 0.893 | 0.906 | 0.899 | 1000 |
| Dress | 0.908 | 0.953 | 0.930 | 1000 |
| Coat | 0.914 | 0.868 | 0.890 | 1000 |
| Sandal | 0.993 | 0.978 | 0.985 | 1000 |
| Shirt | 0.806 | 0.774 | 0.790 | 1000 |
| Sneaker | 0.953 | 0.985 | 0.969 | 1000 |
| Bag | 0.984 | 0.995 | 0.990 | 1000 |
| Ankle boot | 0.978 | 0.959 | 0.968 | 1000 |

![Confusion matrix](confusion_matrix.png)

### Most frequent confusions
- 95x: true **Shirt** predicted as **T-shirt/top**
- 75x: true **T-shirt/top** predicted as **Shirt**
- 60x: true **Coat** predicted as **Shirt**
- 50x: true **Shirt** predicted as **Coat**
- 43x: true **Shirt** predicted as **Pullover**

![Misclassified examples](misclassified.png)

## Analysis (auto-generated)
Train and validation accuracy are close and high: the model generalises well with little overfitting.

## My observations (fill in)
- What worked / what I changed between runs:
- Which classes are hardest and why (look at the confusion matrix and misclassified images):
- What I would try next:
