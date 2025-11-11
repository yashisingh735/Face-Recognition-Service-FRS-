# app/database.py
import os
import logging
import numpy as np
from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from .config import Config

logger = logging.getLogger(__name__)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "faces.db")
# SQLALCHEMY_DATABASE_URL = Config.DATABASE_URL
SQLALCHEMY_DATABASE_URL = "sqlite:///../faces.db"


engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency for database sessions"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()



class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True, index=True)
    identity_name = Column(String, index=True)
    image_path = Column(String)
    embedding = Column(Text)  # JSON string of embedding

Base.metadata.create_all(bind=engine)




class FaceDatabase:
    """Handles reading embeddings directly from SQLite"""

    def __init__(self, db_path=None):
        if db_path is None:
            db_path = DB_PATH 
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"❌ Database not found at {db_path}")
        self.db_path = db_path
        logger.info(f"✅ Using database at {db_path}")

    def get_all_embeddings(self):
        """Return a dict: {identity_name: avg_embedding}"""
        import sqlite3
        import numpy as np
        import json

        conn = sqlite3.connect(self.db_path)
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

        avg_embeddings = {}
        for name, emb_list in emb_lists.items():
            avg_embeddings[name] = np.mean(emb_list, axis=0)

        return avg_embeddings

  
 