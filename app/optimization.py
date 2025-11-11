import os
import cv2
import torch
import onnxruntime as ort
import numpy as np
from insightface.app import FaceAnalysis
import time

class OptimizedFaceRecognizer:
    def __init__(self, model_path=None):
        self.providers = ['CPUExecutionProvider']
        if torch.cuda.is_available():
            self.providers.insert(0, 'CUDAExecutionProvider')

        if model_path and os.path.exists(model_path):
            self.session = ort.InferenceSession(model_path, providers=self.providers)
            self.use_onnx = True
        else:
            self.app = FaceAnalysis(name='buffalo_l', providers=self.providers)
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            self.use_onnx = False

    def extract_features_onnx(self, face_image):
        """Extract features using ONNX model"""
        input_tensor = self.preprocess(face_image)
        outputs = self.session.run(None, {"input": input_tensor})
        return outputs[0][0]

    def extract_features_torch(self, face_image):
        """Extract features using PyTorch model"""
        faces = self.app.get(face_image)
        if len(faces) == 0:
            return None
        return faces[0].embedding

    def extract_features(self, face_image):
        """Extract features using optimized model"""
        if self.use_onnx:
            return self.extract_features_onnx(face_image)
        else:
            return self.extract_features_torch(face_image)

    def preprocess(self, image):
        """Preprocess image for ONNX model"""
        image = cv2.resize(image, (112, 112))
        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        image = np.transpose(image, (2, 0, 1))
        return np.expand_dims(image, axis=0)

    def benchmark(self, test_images, num_runs=100):
        """Benchmark inference speed"""
        times = []
        for _ in range(num_runs):
            for image in test_images:
                start = time.time()
                self.extract_features(image)
                end = time.time()
                times.append(end - start)

        avg_time = np.mean(times)
        fps = 1.0 / avg_time
        return {
            "average_latency_ms": avg_time * 1000,
            "fps": fps,
            "total_runs": len(times)
        }