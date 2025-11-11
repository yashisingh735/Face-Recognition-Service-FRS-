import os
import sys
import cv2
import json
import time
import torch
import numpy as np
import threading
import queue
import sqlite3
import logging

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.face_detector_yolo import FaceDetector
from app.face_recognizer import FaceRecognizer

logger = logging.getLogger("FaceRec")
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
ch.setFormatter(formatter)
logger.addHandler(ch)



def load_embeddings(db_path):
    try:
        logger.info("Starting to load average embeddings per identity (raw SQLite)...")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT identity_name, embedding FROM face_embeddings")
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            raise ValueError("❌ No embeddings found in database!")

        emb_lists = {}
        for name, emb_str in rows:
            try:
                emb = np.array(json.loads(emb_str), dtype=np.float32)
                if name not in emb_lists:
                    emb_lists[name] = []
                emb_lists[name].append(emb)
            except Exception as e:
                logger.error(f"Error parsing embedding for {name}: {e}")

        names, embeddings = [], []
        for name, emb_list in emb_lists.items():
            avg_emb = np.mean(emb_list, axis=0)
            if avg_emb.ndim == 1 and avg_emb.shape[0] >= 256:
                embeddings.append(avg_emb)
                names.append(name)
            else:
                logger.warning(f"Skipping {name}: invalid embedding shape {avg_emb.shape}")

        if not embeddings:
            raise ValueError("❌ No valid embeddings after averaging!")

        embeddings = np.stack(embeddings)
        logger.info(f"✅ Loaded {len(embeddings)} averaged embeddings from database.")
        return names, embeddings
    except Exception as e:
        logger.exception(f"Error loading embeddings: {e}")
        raise

def detection_thread(detector, frame_queue, result_queue, stop_flag):
    while not stop_flag.is_set():
        try:
            frame = frame_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        small_frame = cv2.resize(frame, None, fx=0.6, fy=0.6)
        faces = detector.detect_faces(small_frame)
        result_queue.put((faces, small_frame))

def main():
    db_path = "./faces.db"
    names, embeddings = load_embeddings(db_path)
    db_embeddings = torch.from_numpy(embeddings).float()
    db_embeddings = db_embeddings / db_embeddings.norm(dim=1, keepdim=True)

    detector = FaceDetector()
    recognizer = FaceRecognizer()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        logger.error("❌ Could not open camera.")
        return

    logger.info("✅ Camera started. Press 'Q' to quit.")

    THRESHOLD = 0.45
    prev_time = 0
    fps_display = 0

    frame_queue = queue.Queue(maxsize=1)
    result_queue = queue.Queue(maxsize=1)
    stop_flag = threading.Event()

    det_thread = threading.Thread(
        target=detection_thread,
        args=(detector, frame_queue, result_queue, stop_flag),
        daemon=True
    )
    det_thread.start()

    faces, small_frame = [], None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if not frame_queue.full():
            frame_queue.put_nowait(frame)

        try:
            faces, small_frame = result_queue.get_nowait()
        except queue.Empty:
            pass

        if small_frame is not None:
            for f in faces:
                bbox = f["bbox"]
                x1, y1, x2, y2 = map(int, bbox)
                aligned_face = f["aligned_face"]

                emb = recognizer.extract_embedding(aligned_face)
                if emb is None:
                    continue

                emb = torch.tensor(emb, dtype=torch.float32)
                emb = emb / emb.norm()

                sim = torch.mm(emb.unsqueeze(0), db_embeddings.T)
                best_idx = torch.argmax(sim).item()
                best_score = sim[0, best_idx].item()

                name = names[best_idx] if best_score > THRESHOLD else "Unknown"

                scale_x = frame.shape[1] / small_frame.shape[1]
                scale_y = frame.shape[0] / small_frame.shape[0]
                x1, y1, x2, y2 = int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} ({best_score:.2f})", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        current_time = time.time()
        if prev_time:
            fps_display = 0.9 * fps_display + 0.1 * (1 / (current_time - prev_time))
        prev_time = current_time

        cv2.putText(frame, f"FPS: {fps_display:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("⚡ Fast Face Recognition (CPU)", frame)

        if cv2.waitKey(1) & 0xFF in [ord('q'), 27]:
            logger.info("👋 Exiting...")
            break

    stop_flag.set()
    det_thread.join()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
