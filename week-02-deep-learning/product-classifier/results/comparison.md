# Run comparison

| Run | Model | Optimizer | LR | Augment | Epochs run | Best epoch | Train acc | Val acc | **Test acc** | Test macro F1 | Params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| simple_cnn_adamw_lr0.001_bs64 | simple_cnn | adamw | 0.001 | True | 20 | 20 | 0.9291 | 0.9382 | **0.9312** | 0.9311 | 288,170 |
| simple_cnn_no_aug | simple_cnn | adamw | 0.001 | False | 8 | 8 | 0.9476 | 0.9351 | **0.9294** | 0.9290 | 288,170 |
| simple_cnn_sgd | simple_cnn | sgd | 0.01 | True | 20 | 20 | 0.9211 | 0.9344 | **0.9259** | 0.9258 | 288,170 |

![Comparison](comparison.png)

**Best run by test accuracy:** `simple_cnn_adamw_lr0.001_bs64` (0.9312).

Choose the final model using *validation* results and treat the test score as the final report. Differences below ~0.5% are within run-to-run noise.
