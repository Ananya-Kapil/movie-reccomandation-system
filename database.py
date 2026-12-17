
import sqlite3
import hashlib
import secrets
from pathlib import Path


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "cinematch.db"

DB_PATH.parent.mkdir(exist_ok=True)


def get_connection():

    return sqlite3.connect(DB_PATH)


# ==========================================
# CREATE DATABASE TABLES
# ==========================================

def initialize_database():

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ratings (
                rating_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                rating REAL NOT NULL CHECK(rating >= 0.5 AND rating <= 5),
                rated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, movie_id),
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS preferences (
                preference_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                genre TEXT NOT NULL,
                UNIQUE(user_id, genre),
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            )
        """)

        conn.commit()


# ==========================================
# PASSWORD HASHING
# ==========================================

def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310000
    ).hex()

    return password_hash, salt


# ==========================================
# REGISTER USER
# ==========================================

def register_user(username, password):

    username = username.strip()

    if not username or len(username) > 50:
        return False, "Username must contain 1–50 characters."

    if len(password) < 8:
        return False, "Password must be at least 8 characters."

    password_hash, salt = hash_password(password)

    try:

        with get_connection() as conn:

            conn.execute("""
                INSERT INTO users (
                    username,
                    password_hash,
                    password_salt
                )
                VALUES (?, ?, ?)
            """, (username, password_hash, salt))

            conn.commit()

        return True, "Account created successfully!"

    except sqlite3.IntegrityError:

        return False, "Username already exists."


# ==========================================
# LOGIN USER
# ==========================================

def login_user(username, password):

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT user_id, password_hash, password_salt
            FROM users
            WHERE username = ?
        """, (username.strip(),))

        user = cursor.fetchone()

    if user is None:
        return None

    user_id, stored_hash, salt = user

    entered_hash, _ = hash_password(password, salt)

    if secrets.compare_digest(entered_hash, stored_hash):
        return user_id

    return None


# ==========================================
# SAVE MOVIE RATING
# ==========================================

def save_rating(user_id, movie_id, rating):

    if not 0.5 <= rating <= 5:
        return False

    try:

        with get_connection() as conn:

            conn.execute("""
                INSERT INTO ratings (user_id, movie_id, rating)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id, movie_id)
                DO UPDATE SET
                    rating = excluded.rating,
                    rated_at = CURRENT_TIMESTAMP
            """, (user_id, movie_id, rating))

            conn.commit()

        return True

    except sqlite3.Error:
        return False


# ==========================================
# GET USER RATINGS
# ==========================================

def get_user_ratings(user_id):

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT movie_id, rating
            FROM ratings
            WHERE user_id = ?
        """, (user_id,))

        return cursor.fetchall()


# ==========================================
# SAVE GENRE PREFERENCE
# ==========================================

def save_preferences(user_id, genres):

    try:

        with get_connection() as conn:

            conn.execute(
                "DELETE FROM preferences WHERE user_id = ?",
                (user_id,)
            )

            conn.executemany("""
                INSERT INTO preferences (user_id, genre)
                VALUES (?, ?)
            """, [
                (user_id, genre)
                for genre in set(genres)
            ])

            conn.commit()

        return True

    except sqlite3.Error:
        return False


# ==========================================
# GET GENRE PREFERENCES
# ==========================================

def get_preferences(user_id):

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT genre
            FROM preferences
            WHERE user_id = ?
        """, (user_id,))

        return [row[0] for row in cursor.fetchall()]


# ==========================================
# INITIALIZE DATABASE
# ==========================================

if __name__ == "__main__":

    initialize_database()

    print("CineMatch database initialized successfully!")
