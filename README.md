# Object Detection using YOLOv8

A Python pipeline using YOLOv8n (Ultralytics, pretrained on COCO) to detect
and localize objects in images, with inference timing to evaluate
real-time feasibility.

## What this project actually does (and what's verified working)

1. **Loads a pretrained YOLOv8n model** — the nano variant, chosen
   specifically because it's the fastest YOLOv8 variant, making it the
   right choice for real-time or resource-constrained deployment.
2. **Runs object detection** on input images, drawing bounding boxes with
   class labels and confidence scores.
3. **Benchmarks inference latency** — separates one-time model warm-up
   overhead from steady-state inference speed (the correct way to report
   this, since including cold-start time would misrepresent real
   performance).

✅ **Verified results** (on 2 real-world test photos, CPU inference, no GPU):
- `bus.jpg`: correctly detected 1 bus + 4 people + 1 stop sign (confidence
  0.26–0.87)
- `zidane.jpg`: correctly detected 2 people + 1 tie
- Steady-state inference: **~207 ms/image** on CPU (excludes first-run
  warm-up, which included a one-time ~6MB model download)
- All 4 automated tests pass (`pytest tests/`)

## Honest scope / limitations

- **"Real-time" claim is architectural, not demonstrated end-to-end here.**
  YOLOv8n is designed for real-time use (its speed/accuracy trade-off is
  the reason it's chosen over larger variants), and ~207ms/image on CPU
  implies ~5 FPS — usable for near-real-time applications, but this has
  only been tested on static images, not a live video stream. GPU
  inference or a smaller input resolution would be needed for true
  real-time video (24+ FPS).
- Test images are Ultralytics' own sample images (`bus.jpg`, `zidane.jpg`),
  not custom-collected data. This validates the pipeline works correctly,
  not performance on a specific custom use case.
- Uses the stock pretrained COCO model (80 general object classes) — no
  fine-tuning was done for a specific domain. A real deployment (e.g.
  safety equipment detection) would need fine-tuning on a labeled
  domain-specific dataset.

## Setup & usage

```bash
pip install ultralytics

# Run on all bundled sample images
python3 detect.py --test

# Run on a single image
python3 detect.py path/to/image.jpg

# Run tests
pytest tests/ -v
```

## Tech stack

Python, Ultralytics YOLOv8, PyTorch, pytest

## Author

Jerolin Sanchana S
