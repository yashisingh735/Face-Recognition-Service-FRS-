from ultralytics import YOLO
import cv2
import mediapipe as mp

mp_face = mp.solutions.face_mesh

class FaceDetector:
    def __init__(self, model_path='../yolov8n-face.pt', conf_threshold=0.5):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.face_mesh = mp_face.FaceMesh(static_image_mode=True)

    def detect_faces(self, image):
        """
        Detect faces and return bbox, confidence, aligned_face, and landmarks
        """
        results = self.model.predict(image, conf=self.conf_threshold, verbose=False)
        faces = []

        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy() if hasattr(result.boxes.xyxy, "cpu") else result.boxes.xyxy
            confs = result.boxes.conf.cpu().numpy() if hasattr(result.boxes.conf, "cpu") else result.boxes.conf

            for box, conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box.tolist())
                cropped = image[y1:y2, x1:x2]
                if cropped.size == 0:
                    continue

                landmarks = []
                rgb_face = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                mp_results = self.face_mesh.process(rgb_face)
                if mp_results.multi_face_landmarks:
                    for lm in mp_results.multi_face_landmarks[0].landmark:
                        landmarks.append([lm.x, lm.y, lm.z])

                faces.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float(conf),
                    "aligned_face": cropped,
                    "landmarks": landmarks
                })

        return faces
