"""
Automated tests for the YOLOv8 detection pipeline.
Run with: pytest tests/
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detect import detect, get_model


def test_model_loads():
    model = get_model()
    assert model is not None


def test_detects_objects_in_bus_image():
    detections, elapsed_ms = detect("sample_images/bus.jpg")
    class_names = [d[0] for d in detections]
    assert "bus" in class_names
    assert "person" in class_names
    assert elapsed_ms > 0


def test_detects_objects_in_zidane_image():
    detections, elapsed_ms = detect("sample_images/zidane.jpg")
    class_names = [d[0] for d in detections]
    assert "person" in class_names
    assert len(detections) > 0


def test_output_image_created():
    detect("sample_images/bus.jpg")
    assert os.path.exists("outputs/bus_detected.jpg")
