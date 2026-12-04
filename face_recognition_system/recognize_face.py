"""
recognize_face.py - Real-Time Face Recognition Module
Opens the webcam, detects and recognizes faces in every frame,
draws bounding boxes, and overlays names using stored encodings.
"""

import face_recognition
import cv2
import numpy as np
from train_model import load_all_encodings


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
TOLERANCE        = 0.50   # Lower = stricter match (0.4–0.6 recommended)
SCALE_FACTOR     = 0.5    # Downscale frame for faster processing
PROCESS_EVERY_N  = 2      # Process every Nth frame (reduces CPU load)

# Colors (BGR format for OpenCV)
COLOR_KNOWN   = (0, 255, 0)    # Green for recognized faces
COLOR_UNKNOWN = (0, 0, 255)    # Red for unknown faces
COLOR_TEXT    = (255, 255, 255) # White text


def start_recognition():
    """
    Main real-time recognition loop:
    1. Load all known face encodings from the encodings folder
    2. Open the webcam
    3. On every frame: detect faces, compare to known encodings
    4. Draw labeled bounding boxes on the frame
    5. Display the annotated video
    """

    print("\n" + "=" * 50)
    print("      STARTING FACE RECOGNITION")
    print("=" * 50)

    # ── Step 1: Load known face encodings ──
    known_encodings, known_names = load_all_encodings()

    if not known_encodings:
        print("[WARNING] No face encodings found.")
        print("[INFO] Please register faces and train the model first.")
        return

    print(f"[INFO] Loaded encodings for {len(known_names)} person(s): {known_names}")
    print("[INFO] Press 'Q' to stop recognition.\n")

    # ── Step 2: Open Webcam ──
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    # Optional: set resolution for better performance on slower machines
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0
    face_locations  = []
    face_names      = []
    face_confidences = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame from webcam.")
            break

        frame_count += 1

        # ── Step 3: Process every Nth frame for performance ──
        if frame_count % PROCESS_EVERY_N == 0:
            # Downscale frame to speed up face detection
            small_frame = cv2.resize(frame, (0, 0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)

            # Convert BGR (OpenCV default) → RGB (face_recognition requirement)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            # Detect face bounding boxes in the downscaled frame
            face_locations = face_recognition.face_locations(rgb_small, model="hog")

            # Compute 128-d encodings for all detected faces
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            face_names       = []
            face_confidences = []

            for face_encoding in face_encodings:
                # Compare this face against all known encodings
                distances = face_recognition.face_distance(known_encodings, face_encoding)
                matches   = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=TOLERANCE)

                name       = "Unknown"
                confidence = 0.0

                if True in matches:
                    best_idx   = np.argmin(distances)
                    name       = known_names[best_idx]
                    # Convert distance to a confidence percentage
                    confidence = round((1 - distances[best_idx]) * 100, 1)

                face_names.append(name)
                face_confidences.append(confidence)

        # ── Step 4: Draw bounding boxes and labels ──
        for (top, right, bottom, left), name, conf in zip(
            face_locations, face_names, face_confidences
        ):
            # Scale coordinates back up to original frame size
            top    = int(top    / SCALE_FACTOR)
            right  = int(right  / SCALE_FACTOR)
            bottom = int(bottom / SCALE_FACTOR)
            left   = int(left   / SCALE_FACTOR)

            # Choose color based on recognition result
            box_color = COLOR_KNOWN if name != "Unknown" else COLOR_UNKNOWN

            # Draw the bounding box
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)

            # Build label string
            label = f"{name}" if name == "Unknown" else f"{name} ({conf}%)"

            # Draw a filled rectangle as the label background
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
            label_w, label_h = label_size
            cv2.rectangle(
                frame,
                (left, top - label_h - 10),
                (left + label_w + 6, top),
                box_color, cv2.FILLED
            )

            # Draw the name label above the bounding box
            cv2.putText(
                frame, label,
                (left + 3, top - 5),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, COLOR_TEXT, 1
            )

        # ── Step 5: Overlay HUD info ──
        face_count = len(face_locations)
        cv2.putText(frame, f"Faces Detected: {face_count}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 0), 2)
        cv2.putText(frame, "Press Q to Quit", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        # Show the annotated frame
        cv2.imshow("Face Recognition System - Live", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Recognition stopped by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera closed.")


if __name__ == "__main__":
    start_recognition()
