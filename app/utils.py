import cv2
import numpy as np
import json

import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

def align_face_opencv(image, landmarks):
    """
    Align face using 5-point landmarks from OpenCV/Mediapipe.
    landmarks: numpy array of shape (5,2) - [left_eye, right_eye, nose, left_mouth, right_mouth]
    """
    left_eye = landmarks[0]
    right_eye = landmarks[1]

    eye_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
    angle = np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]) * 180 / np.pi

    M = cv2.getRotationMatrix2D(eye_center, angle, 1.0)
    aligned = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))

    return aligned

def detect_landmarks(image):
    """
    Detect 5-point landmarks using Mediapipe Face Mesh
    Returns a list of (x, y) coordinates for [left_eye, right_eye, nose, left_mouth, right_mouth]
    """
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.multi_face_landmarks:
            return None

        mesh = results.multi_face_landmarks[0]
        h, w, _ = image.shape

        landmarks_idx = {
            "left_eye": 33,
            "right_eye": 263,
            "nose": 1,
            "left_mouth": 61,
            "right_mouth": 291
        }

        points = []
        for key in ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"]:
            lm = mesh.landmark[landmarks_idx[key]]
            points.append([int(lm.x * w), int(lm.y * h)])

        return np.array(points)

def preprocess_image(image_path):
    """Load image and convert to RGB"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def save_embedding(embedding, filename):
    """Save embedding as JSON"""
    with open(filename, 'w') as f:
        json.dump(embedding.tolist(), f)

def load_embedding(filename):
    """Load embedding from JSON"""
    with open(filename, 'r') as f:
        return np.array(json.load(f))

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def l2_distance(a, b):
    """Compute L2 distance between two vectors"""
    return np.linalg.norm(a - b)
