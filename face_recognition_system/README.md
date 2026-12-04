# 🎯 Face Recognition System

A real-time face recognition system built with Python, OpenCV, `face_recognition`, and MongoDB.
Detects and identifies faces through your webcam, draws labeled bounding boxes, and stores user profiles in a database.

---

## 📁 Folder Structure

```
face_recognition_system/
│
├── app.py                  # Main menu — entry point
├── register_face.py        # Capture face images & save to MongoDB
├── train_model.py          # Generate face encodings from images
├── recognize_face.py       # Real-time webcam recognition
├── db.py                   # MongoDB connection & helpers
├── requirements.txt        # Python dependencies
│
├── dataset/                # Auto-created — stores captured face images
│   └── John_Doe/
│       ├── John_Doe_1.jpg
│       └── ...
│
└── encodings/              # Auto-created — stores .npy encoding files
    └── John_Doe.npy
```

---

## ✅ Prerequisites

| Tool | Version | Download |
|------|---------|----------|
| Python | 3.9 – 3.11 | https://python.org |
| MongoDB Community | 6.x or 7.x | https://www.mongodb.com/try/download/community |
| VS Code | Latest | https://code.visualstudio.com |
| CMake | 3.x | https://cmake.org/download/ |
| Visual C++ Build Tools | Latest | https://aka.ms/vs/17/release/vs_BuildTools.exe |

> ⚠️ **Python 3.12+ is NOT recommended** — `dlib` may not have a prebuilt wheel yet.

---

## 🚀 Step-by-Step Setup (Windows + VS Code)

### Step 1 — Create the Project Folder

Open **VS Code**, then open the integrated terminal (`Ctrl + `` ` ``):

```bash
mkdir face_recognition_system
cd face_recognition_system
```

Copy all the project files into this folder.

---

### Step 2 — Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate it:

```bash
# Windows (Command Prompt / PowerShell)
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

---

### Step 3 — Install CMake and Visual C++ Build Tools

`dlib` compiles from source on Windows and requires these tools.

**3a. Install CMake:**
- Download from https://cmake.org/download/
- During installation ✅ check "Add CMake to PATH"
- Verify: `cmake --version`

**3b. Install Visual C++ Build Tools:**
- Download from: https://aka.ms/vs/17/release/vs_BuildTools.exe
- Run the installer
- Select: **"Desktop development with C++"**
- Install and restart your PC

---

### Step 4 — Install dlib

`dlib` must be installed separately before `face_recognition`:

```bash
pip install dlib
```

> If this fails, try the prebuilt wheel approach:
>
> ```bash
> pip install https://github.com/jloh02/dlib/releases/download/v19.22/dlib-19.22.99-cp39-cp39-win_amd64.whl
> ```
>
> Replace `cp39` with your Python version (`cp310` for 3.10, `cp311` for 3.11).

---

### Step 5 — Install All Other Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `opencv-python` — webcam access and image processing
- `face_recognition` — face detection and encoding
- `numpy` — numerical operations
- `pymongo` — MongoDB Python driver

---

### Step 6 — Install and Start MongoDB

**6a. Download MongoDB Community Server:**
- Go to: https://www.mongodb.com/try/download/community
- Download the `.msi` installer for Windows
- Run the installer (choose "Complete" setup)
- ✅ Check "Install MongoDB as a Service"

**6b. Start MongoDB (if not running as service):**

```bash
# Start manually (if needed)
net start MongoDB

# Or run mongod directly
"C:\Program Files\MongoDB\Server\7.0\bin\mongod.exe" --dbpath C:\data\db
```

**6c. Verify MongoDB is running:**

```bash
mongosh
# Should connect and show: "Connected to: mongodb://127.0.0.1:27017/"
# Type: exit  to quit mongosh
```

The app connects to `mongodb://localhost:27017/` automatically.

---

### Step 7 — Select Python Interpreter in VS Code

1. Press `Ctrl + Shift + P`
2. Type: **"Python: Select Interpreter"**
3. Choose the one from your `venv` folder: `./venv/Scripts/python.exe`

---

## ▶️ Running the Application

Make sure you're inside the project folder with `(venv)` active:

```bash
python app.py
```

You'll see:

```
╔══════════════════════════════════════════════════════╗
║          FACE RECOGNITION SYSTEM  v1.0               ║
╚══════════════════════════════════════════════════════╝

  MAIN MENU
  [1]  Register New Face
  [2]  Train / Update Model
  [3]  Start Face Recognition
  [4]  View Registered Users
  [5]  Exit
```

---

## 📖 How to Use

### Registering a New Person

1. Select **[1] Register New Face**
2. Enter the person's **Name, Address, and Phone/ID**
3. Look at the webcam — the system will auto-capture **20 face images**
4. Press `Q` to cancel at any time

### Training the Model

1. Select **[2] Train / Update Model**
2. The system reads all images in `dataset/`, computes face encodings, and saves `.npy` files in `encodings/`
3. Do this every time you register a new person

### Starting Recognition

1. Select **[3] Start Face Recognition**
2. Your webcam opens
3. Recognized faces get a **green box + name + confidence %**
4. Unknown faces get a **red box + "Unknown"**
5. Press `Q` to stop

### Viewing Registered Users

1. Select **[4] View Registered Users**
2. Lists all users from MongoDB with name, phone, address, and registration date

---

## 🗃️ MongoDB Schema

**Database:** `face_recognition_db`
**Collection:** `registered_users`

```json
{
  "_id": ObjectId("..."),
  "name": "John Doe",
  "address": "123 Main Street, City",
  "phone": "+91-9876543210",
  "encoding_path": "encodings/John_Doe.npy",
  "image_paths": [
    "dataset/John_Doe/John_Doe_1.jpg",
    "dataset/John_Doe/John_Doe_2.jpg",
    "..."
  ],
  "registered_at": ISODate("2024-01-15T10:30:00Z")
}
```

---

## ⚙️ Configuration

You can adjust these constants in the source files:

| File | Variable | Default | Description |
|------|----------|---------|-------------|
| `register_face.py` | `NUM_IMAGES` | `20` | Images to capture per person |
| `register_face.py` | `CAPTURE_DELAY` | `0.3` | Seconds between captures |
| `recognize_face.py` | `TOLERANCE` | `0.50` | Match threshold (lower = stricter) |
| `recognize_face.py` | `SCALE_FACTOR` | `0.5` | Frame downscale (higher = slower but more accurate) |
| `recognize_face.py` | `PROCESS_EVERY_N` | `2` | Process every Nth frame |
| `db.py` | `MONGO_URI` | `localhost:27017` | MongoDB connection string |

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `dlib` install fails | Install CMake + Visual C++ Build Tools first (Step 3) |
| `Camera not found` | Check webcam is plugged in; try index `1` instead of `0` in `cv2.VideoCapture(1)` |
| `MongoDB connection failed` | Run `net start MongoDB` or check if `mongod` is running |
| `No face encodings found` | Register a face (Option 1) then train (Option 2) before recognizing |
| Recognition is slow | Lower `SCALE_FACTOR` to `0.25`; increase `PROCESS_EVERY_N` to `3` or `4` |
| Face not recognized | Retrain with more varied images (different lighting, angles) |
| `ModuleNotFoundError` | Activate venv: `venv\Scripts\activate` then `pip install -r requirements.txt` |

---

## 📦 Tech Stack

- **Python 3.9–3.11**
- **face_recognition** — 128-d face encoding via dlib
- **OpenCV** — webcam capture and image annotation
- **dlib** — face detection and landmark prediction
- **NumPy** — encoding comparison via Euclidean distance
- **PyMongo** — MongoDB integration
- **MongoDB** — user profile storage

---

## 📄 License

MIT License — Free to use and modify.
