import cv2
import numpy as np
import os
import time
import face_recognition
from ultralytics import YOLO
from database import log_frame_data, get_all_faces

YOLO_MODEL_PATH = "yolov8n.pt"  
ENCODINGS_DIR = "encodings" 

class VisionCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("Loading YOLO model...")
        self.yolo_model = YOLO(YOLO_MODEL_PATH)
        print("YOLO model loaded.")
        
        self.known_encodings, self.known_names = self.load_encodings()
        self.current_head_count = 0
        self.current_faces = []
        self.last_log_time = time.time()
        self.frame_count = 0
        
    def load_encodings(self):
        encodings = []
        names = []
        faces = get_all_faces()
        for face in faces:
            names.append(face["name"])
            enc = np.array(face["faceEncoding"])
            encodings.append(enc)
        print(f"Loaded {len(names)} encodings from MongoDB.")
        return encodings, names

    def reload_encodings(self):
        self.known_encodings, self.known_names = self.load_encodings()

    def __del__(self):
        self.video.release()

    def get_frame(self):
        success, frame = self.video.read()
        if not success:
            return None
            
        self.frame_count += 1
        
        # Optimize by downscaling for face recognition
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        
        # 1. YOLO Head Count (Person detection)
        results = self.yolo_model.predict(frame, conf=0.25, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        
        person_mask = classes == 0 # class 0 is 'person'
        person_boxes = boxes[person_mask]
        self.current_head_count = len(person_boxes)
        
        # Draw YOLO Boxes
        for box in person_boxes:
            x1, y1, x2, y2 = map(int, box)
            # Use distinct color for head detecting box (Cyan)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(frame, "Head", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
        # 2. Face Recognition
        # Process every N frames or just do it if it's fast enough. We'll do every 2 frames
        face_names = self.current_faces
        if self.frame_count % 2 == 0:
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_small, model="hog")
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
            
            face_names = []
            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(self.known_encodings, face_encoding, tolerance=0.5)
                name = "Unknown"
                if True in matches:
                    face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    name = self.known_names[best_match_index]
                face_names.append(name)
            self.current_faces = face_names
            self.last_face_locations = face_locations
        elif hasattr(self, 'last_face_locations'):
            face_locations = self.last_face_locations
        else:
            face_locations = []
            
        # Draw Face Recognition Boxes
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 2
            right *= 2
            bottom *= 2
            left *= 2
            
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            # Add an inner rectangle for recognized faces to distinguish from YOLO
            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
            
            label_size, _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
            label_w, label_h = label_size
            cv2.rectangle(frame, (left, top - label_h - 10), (left + label_w + 6, top), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 3, top - 5), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
            
        # Draw HUD Stats directly on frame
        cv2.putText(frame, f"Heads: {self.current_head_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Identified: {len([n for n in face_names if n != 'Unknown'])}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
        # 3. Log data to MongoDB
        current_time = time.time()
        if current_time - self.last_log_time >= 1.0:
            log_frame_data(self.current_head_count, self.current_faces)
            self.last_log_time = current_time
            
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()
