import numpy as np
import os
import logging
from app.config import Config
from app.database import FaceDatabase, FaceEmbedding
from insightface.app import FaceAnalysis

logger = logging.getLogger(__name__)

class FaceRecognizer:
    def __init__(self, device="cpu"):
        """Initialize the FaceRecognizer with FaceAnalysis model."""
        self.device = device
        self.db = FaceDatabase()

        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("✅ FaceRecognizer initialized successfully")

        # Add these:
        self.embeddings = []   # list of np.ndarray
        self.identities = []   # list of strings

    
    def extract_embedding(self, image: np.ndarray) -> np.ndarray | None:
        """
        Extract face embedding from an image.
        Ensures proper color format and handles no-face cases safely.
        """
        import cv2
        if image is None or not isinstance(image, np.ndarray):
            logger.error("❌ Invalid image input to extract_embedding.")
            return None

        # InsightFace expects RGB images
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        faces = self.app.get(rgb_image)
        if not faces:
            logger.warning("⚠️ No face detected in the image.")
            return None

        embedding = faces[0].embedding
        if embedding is None or np.all(embedding == 0):
            logger.warning("⚠️ Empty or zero embedding returned.")
            return None

        logger.info(f"✅ Extracted embedding of shape: {embedding.shape}")
        return embedding


    def search_similar(self, query_embedding: np.ndarray, top_k: int = None):
        """Search for the most similar embeddings in the database."""
        if top_k is None:
            top_k = getattr(Config, "TOP_K", 5)

        known_faces = self.db.get_all_embeddings()
        if not known_faces:
            logger.warning("⚠️ No embeddings found in database.")
            return []

        similarities = []
        for name, stored_embedding in known_faces.items():
            similarity = self.cosine_similarity(query_embedding, stored_embedding)
            similarities.append((name, similarity))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]



    def add_identity(self, session, identity_name: str, file_path: str, embedding: np.ndarray):
        """
        Add a new identity to the database using SQLAlchemy session.
        """
        if embedding is None:
            logger.error("⚠️ Cannot add identity: embedding is None")
            return False

        import json
        embedding_json = json.dumps(embedding.tolist())

        try:
            new_face = FaceEmbedding(
                identity_name=identity_name,
                embedding=embedding_json,
                image_path=file_path 
            )
            session.add(new_face)
            session.commit()
            logger.info(f"✅ Added new identity {identity_name} to database (file: {file_path})")
            return new_face.id 
        except Exception as e:
            session.rollback()
            logger.exception(f"Error adding identity {identity_name}: {e}")
            return False

    
    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        if a is None or b is None:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def recognize_face(self, face_embedding: np.ndarray, threshold: float = None):
        """
        Recognize a face based on its embedding.
        Returns (identity, confidence) if above threshold, otherwise (None, confidence).
        """
        results = self.search_similar(face_embedding, top_k=1)
        if not results:
            return None, 0.0

        identity, confidence = results[0]

        if threshold is None:
            threshold = getattr(Config, "RECOGNITION_THRESHOLD", 0.45)

        logger.info(f"🔍 Recognized {identity} with confidence {confidence:.3f} (threshold={threshold})")

        if confidence >= threshold:
            return identity, confidence
        return None, confidence
