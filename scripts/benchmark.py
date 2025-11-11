import time
import numpy as np
import os
import sys
import json

# Add parent directory (project root) to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.optimization import OptimizedFaceRecognizer
from app.face_detector_yolo import FaceDetector

def create_test_images(num_images=100):
    """Create synthetic test images"""
    return [np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8) for _ in range(num_images)]

def benchmark_detection(detector, test_images):
    """Benchmark face detection"""
    print("Benchmarking Face Detection...")
    times = []

    for image in test_images:
        start = time.time()
        detector.detect_faces(image)
        end = time.time()
        times.append(end - start)

    avg_time = np.mean(times) * 1000  # ms
    fps = 1.0 / np.mean(times)
    print(f"Average Detection Time: {avg_time:.2f} ms | FPS: {fps:.2f}")
    return avg_time, fps

def benchmark_recognition(recognizer, test_faces):
    """Benchmark face recognition"""
    print("Benchmarking Face Recognition...")
    times = []

    for face in test_faces:
        start = time.time()
        recognizer.extract_features(face)
        end = time.time()
        times.append(end - start)

    avg_time = np.mean(times) * 1000  # ms
    fps = 1.0 / np.mean(times)
    print(f"Average Recognition Time: {avg_time:.2f} ms | FPS: {fps:.2f}")
    return avg_time, fps

def main():
    print("Face Recognition Service - Benchmarking")
    print("=" * 50)

    test_images = create_test_images(50)
    test_faces = [img[:112, :112] for img in test_images]

    detector = FaceDetector()
    recognizer = OptimizedFaceRecognizer()

    det_time, det_fps = benchmark_detection(detector, test_images)
    rec_time, rec_fps = benchmark_recognition(recognizer, test_faces)

    total_time_per_frame = det_time + rec_time
    overall_fps = 1000 / total_time_per_frame

    print("\nOverall Performance:")
    print(f"Avg Latency: {total_time_per_frame:.2f} ms | FPS: {overall_fps:.2f}")

    results = {
        "detection": {"avg_latency_ms": det_time, "fps": det_fps},
        "recognition": {"avg_latency_ms": rec_time, "fps": rec_fps},
        "overall": {"avg_latency_ms": total_time_per_frame, "fps": overall_fps},
    }

    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n✅ Results saved to benchmark_results.json")

if __name__ == "__main__":
    main()
