import argparse
from ultralytics import YOLO

def evaluate(data_yaml="coco8.yaml", model_name="yolo11n.pt"):
    model = YOLO(model_name)
    metrics = model.val(data=data_yaml)

    print("\n================ Evaluation Results ================")
    print(f"mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"Mean Precision: {metrics.box.mp:.4f}")
    print(f"Mean Recall   : {metrics.box.mr:.4f}")
    print("====================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLO Model")
    parser.add_argument("--data", type=str, default="coco8.yaml", help="Dataset YAML file")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model path")
    args = parser.parse_args()

    evaluate(args.data, args.model)