
import os
import json
import logging
import cv2
import numpy as np
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.face_detector_yolo import FaceDetector
from app.face_recognizer import FaceRecognizer
from app.database import SessionLocal, FaceEmbedding
from app.utils import preprocess_image

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)

DATA_DIR = "../data/data_set/train"

detector = FaceDetector()
recognizer = FaceRecognizer()
db = SessionLocal()

added_count = 0
skipped_count = 0
error_count = 0

for identity in os.listdir(DATA_DIR):
    identity_path = os.path.join(DATA_DIR, identity)
    if not os.path.isdir(identity_path):
        continue

    logging.info(f"Processing identity: {identity}")

    for img_file in os.listdir(identity_path):
        if not img_file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(identity_path, img_file)

        try:
            image = preprocess_image(img_path)
            if image is None:
                logging.warning(f"Could not read image: {img_path}")
                skipped_count += 1
                continue

            faces = detector.detect_faces(image)
            if not faces:
                logging.warning(f"No face detected in: {img_path}")
                skipped_count += 1
                continue

            embedding = recognizer.extract_embedding(faces[0]["aligned_face"])
            if embedding is None:
                logging.warning(f"Failed to extract embedding: {img_path}")
                skipped_count += 1
                continue

            face_entry = FaceEmbedding(
                identity_name=identity,
                embedding=json.dumps(embedding.tolist()),
                image_path=img_path
            )
            db.add(face_entry)
            added_count += 1

        except Exception as e:
            logging.error(f"Error processing {img_path}: {e}")
            error_count += 1
            continue

db.commit()
db.close()

logging.info(f"Database population complete!")
logging.info(f"Total embeddings added: {added_count}")
logging.info(f"Skipped images: {skipped_count}")
logging.info(f"Errors: {error_count}")
