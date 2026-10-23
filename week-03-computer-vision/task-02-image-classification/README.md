Week 3 / Task 2 — Pretrained Image Classification
Objective

Run inference with pretrained ImageNet classifiers (ResNet, MobileNet, EfficientNet, ConvNeXt) and understand preprocessing, class probabilities, confidence scores, and batch inference.

Structure
task-02-image-classification/
├── NOTES.md                    # documented notes + code examples
├── README.md
├── requirements.txt
├── scripts/
│   ├── classify_image.py       # single image, top-k, choose model
│   ├── batch_inference.py      # folder of images -> outputs/predictions.csv
│   ├── compare_models.py       # params / speed / top-1 across 4 models
│   └── webcam_classify.py      # real-time webcam classification
├── images/                     # put test images here (cat.jpg, etc.)
└── outputs/                    # generated results
Setup
bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

Weights download automatically on first run (needs internet).

Run
bash
python scripts/classify_image.py images/cat.jpg --model resnet50 --topk 5
python scripts/batch_inference.py images --model mobilenet --batch-size 8
python scripts/compare_models.py images/cat.jpg
python scripts/webcam_classify.py --model mobilenet     # press q to quit

Models: resnet50, mobilenet, efficientnet, convnext.

What I learned
Pipeline: preprocess -> model -> logits -> softmax -> top-k.
Preprocessing must match training (resize 256, center crop 224, ImageNet normalization).
Softmax confidence can be overconfident, so use a threshold.
Batching is much faster than one image at a time.
Classification gives one label per image with no location, which motivates object detection in Task 3.
Results

Paste the output of compare_models.py and a few predictions here after running.