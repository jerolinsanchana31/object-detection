"""
Object Detection using YOLOv8 (Ultralytics)

Runs the pretrained YOLOv8n model on input images, draws bounding boxes
for detected objects, and reports per-image inference latency.

Usage:
    python3 detect.py <image_path>
    python3 detect.py --test    (runs on all bundled sample images)
"""
import sys
import os
import time
from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"
TEST_IMAGES_DIR = "sample_images"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

_model = None


def get_model():
    global _model
    if _model is None:
        _model = YOLO(MODEL_NAME)
    return _model


def detect(image_path: str):
    model = get_model()

    start = time.time()
    results = model(image_path, verbose=False)
    elapsed_ms = (time.time() - start) * 1000

    result = results[0]
    out_name = os.path.splitext(os.path.basename(image_path))[0] + "_detected.jpg"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    result.save(out_path)

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])
        detections.append((cls_name, conf))

    print(f"\nImage: {image_path}")
    print(f"Inference time: {elapsed_ms:.1f} ms")
    print(f"Objects detected: {len(detections)}")
    for cls_name, conf in sorted(detections, key=lambda x: -x[1]):
        print(f"  - {cls_name}: {conf:.2f} confidence")
    print(f"Annotated image saved to: {out_path}")

    return detections, elapsed_ms


def run_test_suite():
    images = [f for f in sorted(os.listdir(TEST_IMAGES_DIR))
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    if not images:
        print("No test images found in sample_images/")
        return

    print(f"Running YOLOv8 detection on {len(images)} test images...")
    print("(First run includes one-time model warm-up overhead)")

    all_times = []
    for i, fname in enumerate(images):
        detections, elapsed_ms = detect(os.path.join(TEST_IMAGES_DIR, fname))
        if i > 0:  # skip first run (includes warm-up) for average calc
            all_times.append(elapsed_ms)

    if all_times:
        avg = sum(all_times) / len(all_times)
        print(f"\nAverage steady-state inference time: {avg:.1f} ms/image "
              f"(excluding first-run warm-up)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 detect.py <image_path> | --test")
        sys.exit(1)

    if sys.argv[1] == "--test":
        run_test_suite()
    else:
        detect(sys.argv[1])
