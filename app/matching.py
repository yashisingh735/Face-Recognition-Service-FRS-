import json
import numpy as np
import faiss
from typing import List, Tuple
from .config import Config

class FaceMatcher:
    def __init__(self, dimension: int = 512):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  
        self.embeddings = []
        self.identities = []

    def add_embedding(self, embedding: np.ndarray, identity: str):
        """Add embedding to index"""
        normalized_emb = embedding / np.linalg.norm(embedding)
        self.index.add(normalized_emb.reshape(1, -1))
        self.embeddings.append(normalized_emb)
        self.identities.append(identity)

    def search(self, query_embedding: np.ndarray, top_k: int = None) -> List[Tuple[str, float]]:
        """Search for similar embeddings"""
        if top_k is None:
            top_k = Config.TOP_K

        query_normalized = query_embedding / np.linalg.norm(query_embedding)

        distances, indices = self.index.search(query_normalized.reshape(1, -1), top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.identities):
                results.append((self.identities[idx], float(dist)))

        return results

    def load_from_db(self, db_embeddings):
        """Load embeddings from database"""
        for emb_data in db_embeddings:
            embedding = np.array(json.loads(emb_data.embedding))
            self.add_embedding(embedding, emb_data.identity_name)