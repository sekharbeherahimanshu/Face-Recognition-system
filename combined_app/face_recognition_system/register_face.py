"""
register_face.py - Face Registration Module
Captures multiple face images from webcam, saves them, and stores user data in MongoDB.
"""

import cv2
import os
import time
from db import get_db_connection, insert_user, user_exists


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
DATASET_DIR = "dataset"          # Folder to store captured images
NUM_IMAGES = 20                  # Number of face images to capture per person
CAPTURE_DELAY = 0.3              # Seconds between captures (to get varied images)


def register_new_face():
    """
    Main function to register a new person:
    1. Collect user details (name, address, phone)
    2. Open webcam and capture face images
    3. Save images to dataset folder
    4. Store user info in MongoDB
    """

    print("\n" + "=" * 50)
    print("       REGISTER NEW FACE")
    print("=" * 50)

    # ── Step 1: Collect User Information ──
    name = input("\nEnter Full Name       : ").strip()
    if not name:
        print("[ERROR] Name cannot be empty.")
        return

    address = input("Enter Address         : ").strip()
    phone   = input("Enter Phone / ID      : ").strip()

    # ── Step 2: Check if user already exists ──
    db = get_db_connection()
    if db is None:
        print("[ERROR] Cannot register without database connection.")
        return

    if user_exists(db, name):
        print(f"[WARNING] '{name}' is already registered. Use a different name.")
        return

    # ── Step 3: Create a folder for this person's images ──
    person_dir = os.path.join(DATASET_DIR, name.replace(" ", "_"))
    os.makedirs(person_dir, exist_ok=True)
    print(f"\n[INFO] Images will be saved to: {person_dir}")

    # ── Step 4: Open Webcam ──
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Check if it's connected.")
        return

    # Load OpenCV's built-in face detector (Haar Cascade)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print(f"\n[INFO] Look at the camera. Capturing {NUM_IMAGES} images...")
    print("[INFO] Press 'Q' to cancel.\n")

    captured_paths = []
    img_count = 0
    last_capture_time = time.time()

    while img_count < NUM_IMAGES:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from webcam.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the current frame
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        # Draw bounding boxes around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Overlay status text on the video frame
        status_text = f"Captured: {img_count}/{NUM_IMAGES}"
        cv2.putText(frame, status_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        cv2.putText(frame, f"Registering: {name}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "Press Q to Cancel", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        cv2.imshow("Register New Face - Face Recognition System", frame)

        # Capture image at regular intervals if a face is detected
        current_time = time.time()
        if len(faces) > 0 and (current_time - last_capture_time) >= CAPTURE_DELAY:
            img_filename = os.path.join(person_dir, f"{name}_{img_count + 1}.jpg")
            cv2.imwrite(img_filename, frame)
            captured_paths.append(img_filename)
            img_count += 1
            last_capture_time = current_time
            print(f"  [CAPTURED] Image {img_count}/{NUM_IMAGES}")

        # Press Q to cancel registration
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Registration cancelled by user.")
            cap.release()
            cv2.destroyAllWindows()
            return

    cap.release()
    cv2.destroyAllWindows()

    # ── Step 5: Verify enough images were captured ──
    if img_count < 5:
        print(f"\n[WARNING] Only {img_count} images captured. Minimum 5 required.")
        print("[INFO] Registration aborted. Please try again with better lighting.")
        return

    print(f"\n[SUCCESS] Captured {img_count} images for '{name}'.")

    # ── Step 6: Save user data to MongoDB ──
    # encoding_path will be set after train_model.py runs
    encoding_path = os.path.join("encodings", f"{name.replace(' ', '_')}.npy")

    inserted_id = insert_user(
        db=db,
        name=name,
        address=address,
        phone=phone,
        encoding_path=encoding_path,
        image_paths=captured_paths
    )

    print(f"[DB] User '{name}' saved to MongoDB (ID: {inserted_id})")
    print("\n[NEXT STEP] Run 'Train Model' from the main menu to generate face encodings.")
    print("=" * 50)


if __name__ == "__main__":
    register_new_face()
