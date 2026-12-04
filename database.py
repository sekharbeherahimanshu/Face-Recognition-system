import os
import datetime
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DATABASE_NAME = os.getenv("DATABASE_NAME", "combined_vision_db")

def get_db():
    client = MongoClient(MONGO_URI)
    return client[DATABASE_NAME]

def log_frame_data(head_count, recognized_faces):
    db = get_db()
    collection = db["frame_logs"]
    data = {
        "timestamp": datetime.datetime.utcnow(),
        "head_count": head_count,
        "recognized_faces": recognized_faces
    }
    collection.insert_one(data)

def get_recent_logs(limit=20):
    db = get_db()
    collection = db["frame_logs"]
    # Sort descending by timestamp, but we'll reverse them in the app for chronological charts
    logs = list(collection.find({}, {'_id': 0}).sort("timestamp", -1).limit(limit))
    return logs[::-1]

def save_face(name, encoding, image_b64=None):
    db = get_db()
    collection = db["faces"]
    # encoding is a numpy array, convert to list so it can be stored in MongoDB
    encoding_list = encoding.tolist()
    
    # Optional: prevent duplicate by name
    existing = collection.find_one({"name": name})
    if existing:
        collection.update_one({"name": name}, {"$set": {"faceEncoding": encoding_list, "image": image_b64}})
    else:
        doc = {
            "name": name,
            "faceEncoding": encoding_list,
            "image": image_b64,
            "created_at": datetime.datetime.utcnow()
        }
        collection.insert_one(doc)

def get_all_faces():
    db = get_db()
    collection = db["faces"]
    return list(collection.find({}))

def delete_face(name):
    db = get_db()
    collection = db["faces"]
    collection.delete_one({"name": name})
