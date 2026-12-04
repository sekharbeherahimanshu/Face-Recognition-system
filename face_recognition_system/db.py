"""
db.py - MongoDB Connection Module
Handles all database connections and operations for the Face Recognition System.
"""

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
import datetime


# ─────────────────────────────────────────────
#  MongoDB Configuration
# ─────────────────────────────────────────────
MONGO_URI = "mongodb://localhost:27017/"
DATABASE_NAME = "face_recognition_db"
COLLECTION_NAME = "registered_users"


def get_db_connection():
    """
    Establish a connection to the MongoDB server.
    Returns the database object or None if connection fails.
    """
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        # Ping the server to confirm connection is alive
        client.admin.command("ping")
        db = client[DATABASE_NAME]
        print("[DB] ✅ Connected to MongoDB successfully.")
        return db
    except (ConnectionFailure, ServerSelectionTimeoutError) as e:
        print(f"[DB] ❌ Could not connect to MongoDB: {e}")
        print("[DB] Make sure MongoDB is running: 'mongod' or start MongoDB service.")
        return None


def insert_user(db, name, address, phone, encoding_path, image_paths):
    """
    Insert a new registered user into the database.

    Schema:
    {
        "name":          str   - Full name of the person
        "address":       str   - Home/office address
        "phone":         str   - Phone number or ID
        "encoding_path": str   - Path to the saved .npy encoding file
        "image_paths":   list  - List of captured face image paths
        "registered_at": datetime - Timestamp of registration
    }
    """
    collection = db[COLLECTION_NAME]
    user_doc = {
        "name": name,
        "address": address,
        "phone": phone,
        "encoding_path": encoding_path,
        "image_paths": image_paths,
        "registered_at": datetime.datetime.utcnow()
    }
    result = collection.insert_one(user_doc)
    return result.inserted_id


def get_all_users(db):
    """
    Retrieve all registered users from the database.
    Returns a list of user documents.
    """
    collection = db[COLLECTION_NAME]
    return list(collection.find({}, {"_id": 0}))  # Exclude internal _id from output


def get_user_by_name(db, name):
    """
    Find a specific user by their name (case-insensitive).
    """
    collection = db[COLLECTION_NAME]
    return collection.find_one({"name": {"$regex": f"^{name}$", "$options": "i"}})


def user_exists(db, name):
    """
    Check if a user with the given name is already registered.
    Returns True if exists, False otherwise.
    """
    collection = db[COLLECTION_NAME]
    return collection.count_documents({"name": name}) > 0


def delete_user(db, name):
    """
    Delete a user record by name.
    """
    collection = db[COLLECTION_NAME]
    result = collection.delete_one({"name": name})
    return result.deleted_count > 0
