#!/usr/bin/env python3
"""
Evaluate face recognition accuracy (CPU only)
"""

import os
import sys
import json
import numpy as np
import cv2
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.face_detector_yolo import FaceDetector
from app.face_recognizer import FaceRecognizer
from app.database import SessionLocal, FaceEmbedding
from app.evaluation import FaceRecognitionEvaluator

def load_test_dataset(data_dir):
    """Load test dataset with ground truth"""
    test_data = []
    for identity_dir in os.listdir(data_dir):
        identity_path = os.path.join(data_dir, identity_dir)
        if not os.path.isdir(identity_path):
            continue
        for img_file in os.listdir(identity_path):
            if img_file.lower().endswith((".jpg", ".png", ".jpeg")):
                test_data.append({
                    "identity": identity_dir,
                    "image_path": os.path.join(identity_path, img_file)
                })
    return test_data


def evaluate(test_data, detector, recognizer, evaluator):
    """Evaluate recognition performance"""
    for sample in tqdm(test_data, desc="Evaluating"):
        try:
            img = cv2.imread(sample["image_path"])
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = detector.detect_faces(img_rgb)
            if not faces:
                continue

            face_img = faces[0]["aligned_face"]
            embedding = recognizer.extract_embedding(face_img)
            if embedding is None:
                continue

            identity, confidence = recognizer.recognize_face(embedding)
            evaluator.add_prediction(sample["identity"], identity or "unknown", confidence)

        except Exception as e:
            print(f"⚠️ Error processing {sample['image_path']}: {e}")


def main():
    print("🧠 Face Recognition Evaluation (CPU Only)")
    print("=" * 50)

    data_dir = "../data/data_set/validate"
    if not os.path.exists(data_dir):
        print(f"❌ Dataset not found: {data_dir}")
        return

    # Initialize detector and recognizer (CPU only)
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    recognizer.device = "cpu"  

    # Load embeddings from DB
    db = SessionLocal()
    rows = db.query(FaceEmbedding).all()
    print(f"🔍 Found {len(rows)} rows in DB:")
    for r in rows[:5]:
        print(f"  -> {r.identity_name[:20]} | len={len(json.loads(r.embedding))}")

    for row in rows:
        recognizer.embeddings.append(np.array(json.loads(row.embedding)))
        recognizer.identities.append(row.identity_name)
    db.close()

    print(f"✅ Loaded {len(recognizer.identities)} identities from DB.")

    if len(recognizer.identities) == 0:
        print("⚠️ Database is empty — run your embedding generator first.")
        return

    test_data = load_test_dataset(data_dir)
    print(f"📂 Loaded {len(test_data)} test samples.")

    evaluator = FaceRecognitionEvaluator()
    evaluate(test_data, detector, recognizer, evaluator)

    # Metrics
    results = evaluator.calculate_metrics()
    print("\n📊 Evaluation Results:")
    print(json.dumps(results, indent=2))

    evaluator.save_results("evaluation_results.json")
    print("\n💾 Saved results to evaluation_results.json")

    # Optional plots
    try:
        evaluator.plot_confusion_matrix("confusion_matrix.png")
        evaluator.plot_score_distribution("score_distribution.png")
        print("📈 Plots saved: confusion_matrix.png, score_distribution.png")
    except Exception as e:
        print(f"⚠️ Plotting skipped: {e}")


if __name__ == "__main__":
    main()
