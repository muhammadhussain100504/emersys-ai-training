# Performance Report: `simple_cnn_sgd`

## Setup
| Item | Value |
|---|---|
| Dataset | fashion_mnist (10 classes) |
| Split (train / val / test) | 51000 / 9000 / 10000 |
| Model | simple_cnn (288,170 parameters, pretrained=n/a) |
| Input | 32x32, 1 channel(s) |
| Optimizer / LR / scheduler | sgd / 0.01 / cosine |
| Batch size | 64 |
| Augmentation | True |
| Epochs run (best epoch) | 20 of 20 max (best: 20) |

## Results
| Metric | Value |
|---|---|
| Train accuracy (best epoch) | 0.9211 |
| Validation accuracy | 0.9344 |
| **Test accuracy** | **0.9259** |
| Test macro F1 | 0.9258 |
| Test loss | 0.2052 |

![Training curves](training_curves.png)

## Per-class performance (test set)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| T-shirt/top | 0.882 | 0.871 | 0.877 | 1000 |
| Trouser | 0.993 | 0.988 | 0.990 | 1000 |
| Pullover | 0.908 | 0.895 | 0.901 | 1000 |
| Dress | 0.940 | 0.918 | 0.929 | 1000 |
| Coat | 0.856 | 0.920 | 0.887 | 1000 |
| Sandal | 0.993 | 0.980 | 0.986 | 1000 |
| Shirt | 0.788 | 0.766 | 0.777 | 1000 |
| Sneaker | 0.936 | 0.983 | 0.959 | 1000 |
| Bag | 0.986 | 0.989 | 0.988 | 1000 |
| Ankle boot | 0.980 | 0.949 | 0.964 | 1000 |

![Confusion matrix](confusion_matrix.png)

### Most frequent confusions
- 94x: true **T-shirt/top** predicted as **Shirt**
- 93x: true **Shirt** predicted as **T-shirt/top**
- 71x: true **Shirt** predicted as **Coat**
- 47x: true **Shirt** predicted as **Pullover**
- 47x: true **Ankle boot** predicted as **Sneaker**

![Misclassified examples](misclassified.png)

## Analysis (auto-generated)
Train and validation accuracy are close and high: the model generalises well with little overfitting.

## My observations (fill in)
- What worked / what I changed between runs:
- Which classes are hardest and why (look at the confusion matrix and misclassified images):
- What I would try next:
