"""
train_model.py - Face Encoding / Training Module
Reads face images from the dataset folder, generates 128-d face encodings
using the face_recognition library, and saves them as .npy files.
"""

import face_recognition
import numpy as np
import os
import cv2


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
DATASET_DIR  = "dataset"    # Folder containing person sub-folders with images
ENCODINGS_DIR = "encodings" # Folder where .npy encoding files will be saved


def train_model():
    """
    Iterate over all person folders in the dataset directory.
    For each person, compute face encodings from their images.
    Save the average encoding as a .npy file in the encodings folder.
    """

    print("\n" + "=" * 50)
    print("         TRAINING FACE MODEL")
    print("=" * 50)

    # Create encodings directory if it doesn't exist
    os.makedirs(ENCODINGS_DIR, exist_ok=True)

    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset folder '{DATASET_DIR}' not found.")
        print("[INFO] Please register faces first using Option 1.")
        return

    person_folders = [
        f for f in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, f))
    ]

    if not person_folders:
        print("[INFO] No person folders found in dataset. Register faces first.")
        return

    print(f"[INFO] Found {len(person_folders)} person(s) to encode.\n")
    trained_count = 0

    for person_name in person_folders:
        person_dir = os.path.join(DATASET_DIR, person_name)
        image_files = [
            f for f in os.listdir(person_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if not image_files:
            print(f"  [SKIP] No images found for '{person_name}'.")
            continue

        print(f"  [ENCODING] Processing '{person_name}' ({len(image_files)} images)...")

        all_encodings = []

        for img_file in image_files:
            img_path = os.path.join(person_dir, img_file)

            # Load image using OpenCV then convert BGR → RGB (face_recognition needs RGB)
            bgr_image = cv2.imread(img_path)
            if bgr_image is None:
                print(f"    [WARN] Could not read image: {img_file}")
                continue

            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

            # Detect face locations in the image
            face_locations = face_recognition.face_locations(rgb_image, model="hog")

            if not face_locations:
                print(f"    [WARN] No face found in: {img_file} — skipping.")
                continue

            # Compute 128-dimensional face encoding for the first detected face
            encodings = face_recognition.face_encodings(rgb_image, face_locations)
            if encodings:
                all_encodings.append(encodings[0])

        # ── Save the mean encoding for this person ──
        if len(all_encodings) == 0:
            print(f"  [SKIP] No valid face encodings found for '{person_name}'.")
            continue

        # Average all encodings to create a robust representative vector
        mean_encoding = np.mean(all_encodings, axis=0)
        save_path = os.path.join(ENCODINGS_DIR, f"{person_name}.npy")
        np.save(save_path, mean_encoding)

        print(f"  [SAVED] Encoding for '{person_name}' → {save_path}")
        print(f"          (Used {len(all_encodings)}/{len(image_files)} images successfully)")
        trained_count += 1

    print(f"\n[DONE] Training complete. {trained_count} person(s) encoded.")
    print("[INFO] You can now start Face Recognition from the main menu.")
    print("=" * 50)


def load_all_encodings():
    """
    Load all saved .npy encoding files from the encodings folder.
    Returns:
        known_encodings (list): List of 128-d numpy arrays
        known_names     (list): Corresponding person names
    """
    known_encodings = []
    known_names     = []

    if not os.path.exists(ENCODINGS_DIR):
        return known_encodings, known_names

    for enc_file in os.listdir(ENCODINGS_DIR):
        if enc_file.endswith(".npy"):
            person_name = enc_file.replace(".npy", "").replace("_", " ")
            enc_path = os.path.join(ENCODINGS_DIR, enc_file)
            encoding = np.load(enc_path)
            known_encodings.append(encoding)
            known_names.append(person_name)

    return known_encodings, known_names


if __name__ == "__main__":
    train_model()
