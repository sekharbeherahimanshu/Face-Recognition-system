"""
app.py - Main Application Entry Point
Provides a simple console menu to access all features of the
Face Recognition System: Register, Train, Recognize, View Users.
"""

import os
import sys
from db import get_db_connection, get_all_users


def clear_screen():
    """Clear the terminal screen (works on Windows and Unix)."""
    os.system("cls" if os.name == "nt" else "clear")


def print_banner():
    """Display the application banner."""
    print("""
╔══════════════════════════════════════════════════════╗
║          FACE RECOGNITION SYSTEM  v1.0               ║
║          Powered by face_recognition + MongoDB       ║
╚══════════════════════════════════════════════════════╝
    """)


def print_menu():
    """Display the main menu options."""
    print("─" * 54)
    print("  MAIN MENU")
    print("─" * 54)
    print("  [1]  Register New Face")
    print("  [2]  Train / Update Model")
    print("  [3]  Start Face Recognition")
    print("  [4]  View Registered Users")
    print("  [5]  Exit")
    print("─" * 54)


def view_registered_users():
    """
    Fetch all users from MongoDB and display their details
    in a formatted table on the console.
    """
    print("\n" + "=" * 54)
    print("         REGISTERED USERS")
    print("=" * 54)

    db = get_db_connection()
    if db is None:
        print("[ERROR] Cannot retrieve users — no database connection.")
        return

    users = get_all_users(db)

    if not users:
        print("[INFO] No users registered yet.")
        return

    print(f"{'#':<4} {'Name':<20} {'Phone/ID':<15} {'Address'}")
    print("-" * 70)

    for i, user in enumerate(users, start=1):
        name    = user.get("name", "N/A")
        phone   = user.get("phone", "N/A")
        address = user.get("address", "N/A")
        reg_at  = user.get("registered_at", "")
        print(f"{i:<4} {name:<20} {phone:<15} {address}")
        if reg_at:
            print(f"     Registered: {reg_at.strftime('%Y-%m-%d %H:%M') if hasattr(reg_at, 'strftime') else reg_at}")
        print()

    print(f"Total: {len(users)} user(s) registered.")
    print("=" * 54)


def create_required_dirs():
    """Create necessary project directories if they don't exist."""
    for folder in ["dataset", "encodings"]:
        os.makedirs(folder, exist_ok=True)


def main():
    """
    Main application loop.
    Handles user menu selection and delegates to appropriate modules.
    """
    create_required_dirs()

    while True:
        clear_screen()
        print_banner()
        print_menu()

        choice = input("\n  Enter your choice (1-5): ").strip()

        if choice == "1":
            # ── Register New Face ──
            from register_face import register_new_face
            register_new_face()
            input("\n  Press ENTER to return to menu...")

        elif choice == "2":
            # ── Train / Update Model ──
            from train_model import train_model
            train_model()
            input("\n  Press ENTER to return to menu...")

        elif choice == "3":
            # ── Start Real-Time Face Recognition ──
            from recognize_face import start_recognition
            start_recognition()
            input("\n  Press ENTER to return to menu...")

        elif choice == "4":
            # ── View Registered Users ──
            view_registered_users()
            input("\n  Press ENTER to return to menu...")

        elif choice == "5":
            print("\n  Goodbye! 👋\n")
            sys.exit(0)

        else:
            print("\n  [WARNING] Invalid choice. Please enter 1–5.")
            input("  Press ENTER to try again...")


if __name__ == "__main__":
    main()
