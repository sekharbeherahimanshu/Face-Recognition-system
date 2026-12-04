# Face Registration System Integration for setup

We've successfully added the highly requested "Face Registration Page" to your existing unified Python/Flask application. This integrates smoothly into your current structure while delivering on all your frontend, backend, and database requirements using **Option 2 (Python+Flask + Face Recognition).**

## Features Implemented
- **Modern Registration UI**: Added a slick, glassmorphism-styled `register.html` page using HTML/JS and Tailwind CSS.
- **Webcam Integration**: The browser asks for camera permission, streams live video, and lets you capture your photo instantly.
- **Auto Face detection**: Automatically finds the face in your picture, extracts its unique encoding template via the python backend, and stores it in MongoDB.
- **Duplicate Prevention**: If you enter the same name again, it will simply overwrite (update) the existing profile to prevent clashes! 
- **Registered User Management**: View all enrolled users grouped nicely on the page, and efficiently delete users on-demand.
- **Live Auto-Reload**: When you register or delete a face, the `camera.py` reloads its models on-the-fly! The main live detection picks up your new profile in a split second without restarting the server!

---

## 💻 Tech Stack Summary
- **Frontend**: HTML5, Vanilla JavaScript, Tailwind CSS (via CDN)
- **Backend**: Python, Flask
- **Face Rec**: `face_recognition` (Python / dlib), OpenCV
- **Database**: MongoDB (via `pymongo`)

---

## Setup & Execution

### 1. Requirements

Make sure your MongoDB is actively running on `mongodb://localhost:27017`.
Check if your `requirements.txt` has the following libraries (which typically you already have):
```txt
flask
opencv-python
numpy
face_recognition
pymongo
ultralytics
```
If you encounter missing packages, run:
```bash
pip install -r requirements.txt
```

### 2. Environment Configurations

Instead of a `.env` file, the active configuration is cleanly kept inside `database.py`. You can adjust it anytime if you host your database on MongoDB Atlas:
```python
MONGO_URI = "mongodb://localhost:27017/"
DATABASE_NAME = "combined_vision_db"
```

### 3. Run the application

To fire up the project locally in VS Code:
1. Open PowerShell or a command prompt in the `e:\rrr\combined_app` directory.
2. Initialize the server:
   ```bash
   python app.py
   ```
3. Look for the `Running on http://0.0.0.0:5000/` prompt.
4. Open your browser and go to `http://localhost:5000/`.

---

## Testing The Project flow
1. When you enter the **Live Dashboard** (`/`), you'll notice a new **"+ Register Face"** button at the top header right next to the "LIVE" status. Click it!
2. Give camera permissions in your web browser. Write down your "Full Name".
3. Align your face, click **📸 Capture Face**.
4. Click **Save to Database**. (It sends the Base64 image to the Flask backend where `face_recognition` finds your exact coordinate encodings!)
5. See your name pop up on the **Registered Users** list.
6. Click **Back to Dashboard** and verify that the system can now track and visualize your name hovering magically over your face in the Live Camera Feed!
