import os

class Config:
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./faces.db")
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./data/uploads")
    DETECTION_THRESHOLD = float(os.getenv("DETECTION_THRESHOLD", "0.5"))
    RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.6"))
    TOP_K = int(os.getenv("TOP_K", "5"))
    MATCH_THRESHOLD = 0.45 