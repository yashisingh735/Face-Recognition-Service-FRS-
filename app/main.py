import logging
import sqlite3
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
import cv2
import numpy as np
import os
import json

from app.database import get_db, FaceEmbedding
from app.face_detector_yolo import FaceDetector
from app.face_recognizer import FaceRecognizer
from app.matching import FaceMatcher
from app.config import Config
from app.utils import preprocess_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


detector = FaceDetector()
recognizer = FaceRecognizer()
matcher = FaceMatcher()

app = FastAPI(title="Face Recognition Service", version="1.0.0")


@app.on_event("startup")
def load_embeddings():
    try:
        logger.info("Starting to load average embeddings per identity (raw SQLite)...")
        db_path = r"C:\Users\Ayush\Desktop\New folder\faces.db"
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT identity_name, embedding FROM face_embeddings")
        rows = cursor.fetchall()
        conn.close()
        emb_lists = {}
        for name, emb_str in rows:
            try:
                emb = np.array(json.loads(emb_str), dtype=np.float32)
                if name not in emb_lists:
                    emb_lists[name] = []
                emb_lists[name].append(emb)
            except Exception as e:
                logger.error(f"Error parsing embedding for {name}: {e}")
        count = 0
        for name, emb_list in emb_lists.items():
            avg_emb = np.mean(emb_list, axis=0)
            matcher.add_embedding(avg_emb, name)
            count += 1
        logger.info(f"Loaded {count} (averaged) embeddings into matcher.")
    except Exception as e:
        logger.exception(f"Error loading embeddings: {e}")

@app.get("/", response_class=HTMLResponse)
def root():
    logger.info("Root endpoint called")
    return """
    <html>
        <head>
            <title>Face Recognition Service</title>
        </head>
        <body>
            <h1>Face Recognition Service</h1>
            <p>Use <a href="/docs">/docs</a> to test the API.</p>
        </body>
    </html>
    """

@app.post("/detect")
async def detect_faces(file: UploadFile = File(...)):
    logger.info(f"Detect endpoint called with file: {file.filename}")
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        faces = detector.detect_faces(image)
        logger.info(f"Detected {len(faces)} face(s) in image {file.filename}")
        return {
            "faces": [
                {"bbox": f["bbox"], "confidence": f["confidence"], "landmarks": f["landmarks"]}
                for f in faces
            ]
        }
    except Exception as e:
        logger.exception(f"Error in detect_faces: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/recognize")
async def recognize_faces(file: UploadFile = File(...)):
    logger.info(f"Recognize endpoint called with file: {file.filename}")
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        faces = detector.detect_faces(image)
        results = []

        if not faces:
            logger.info("No faces detected in the image.")
            return {"results": results}

        for face in faces:
            embedding = recognizer.extract_embedding(face["aligned_face"])
            if embedding is None:
                continue  

            identity, confidence = recognizer.recognize_face(
                embedding, threshold=Config.MATCH_THRESHOLD
            )

            results.append({
                "bbox": face["bbox"],
                "identity": identity,
                "confidence": confidence,
                "landmarks": face["landmarks"]
            })

        logger.info(f"Recognition results: {results}")
        return {"results": results}

    except Exception as e:
        logger.exception(f"Error in recognize_faces: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/add_identity")
async def add_identity(identity_name: str, file: UploadFile = File(...), db: Session = Depends(get_db)):
    logger.info(f"Add identity called for {identity_name} with file {file.filename}")
    try:
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        file_path = os.path.join(Config.UPLOAD_FOLDER, f"{identity_name}_{file.filename}")
        with open(file_path, "wb") as f:
            f.write(await file.read())

        image = preprocess_image(file_path)
        faces = detector.detect_faces(image)
        if not faces:
            logger.warning("No face detected in uploaded image")
            raise HTTPException(status_code=400, detail="No face detected in image")

        embedding = recognizer.extract_embedding(faces[0]["aligned_face"])
        if embedding is None:
            logger.warning("Feature extraction failed")
            raise HTTPException(status_code=400, detail="Could not extract features")

        face_id = recognizer.add_identity(db, identity_name, file_path, embedding)
        matcher.add_embedding(embedding, identity_name)
        logger.info(f"Identity {identity_name} added successfully with ID {face_id}")
        return {"id": face_id, "message": f"Identity {identity_name} added successfully"}
    except Exception as e:
        logger.exception(f"Error in add_identity: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/list_identities")
def list_identities(db: Session = Depends(get_db)):
    try:
        rows = db.query(FaceEmbedding.identity_name).distinct().all()
        identities = [row[0] for row in rows]
        return {"identities": identities}
    except Exception as e:
        logger.exception(f"Error in list_identities: {e}")
        raise HTTPException(status_code=400, detail=str(e))
