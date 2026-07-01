import sqlite3
import datetime
import pandas as pd
from config import DATABASE_FILE

def get_connection():
    """Establishes and returns a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the required database tables if they do not exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Table: detections
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        object_type TEXT NOT NULL,
        confidence REAL NOT NULL,
        camera_id TEXT NOT NULL
    )
    """)

    # Table: tracking
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tracking (
        track_id INTEGER PRIMARY KEY,
        entry_time TEXT NOT NULL,
        exit_time TEXT NOT NULL,
        speed REAL
    )
    """)

    # Table: plates
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS plates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plate_number TEXT NOT NULL,
        image_path TEXT NOT NULL,
        timestamp TEXT NOT NULL
    )
    """)

    # Table: violations
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS violations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        violation_type TEXT NOT NULL,
        track_id INTEGER NOT NULL,
        timestamp TEXT NOT NULL,
        image_path TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()

# Insert Functions
def insert_detection(object_type: str, confidence: float, camera_id: str = "Camera 1"):
    conn = get_connection()
    cursor = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO detections (timestamp, object_type, confidence, camera_id)
        VALUES (?, ?, ?, ?)
    """, (timestamp, object_type, confidence, camera_id))
    conn.commit()
    conn.close()

def insert_or_update_tracking(track_id: int, entry_time: str, exit_time: str, speed: float = 0.0):
    conn = get_connection()
    cursor = conn.cursor()
    # Check if track_id exists
    cursor.execute("SELECT track_id FROM tracking WHERE track_id = ?", (track_id,))
    row = cursor.fetchone()
    if row:
        cursor.execute("""
            UPDATE tracking
            SET exit_time = ?, speed = ?
            WHERE track_id = ?
        """, (exit_time, speed, track_id))
    else:
        cursor.execute("""
            INSERT INTO tracking (track_id, entry_time, exit_time, speed)
            VALUES (?, ?, ?, ?)
        """, (track_id, entry_time, exit_time, speed))
    conn.commit()
    conn.close()

def insert_plate(plate_number: str, image_path: str):
    conn = get_connection()
    cursor = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO plates (plate_number, image_path, timestamp)
        VALUES (?, ?, ?)
    """, (plate_number, image_path, timestamp))
    conn.commit()
    conn.close()

def insert_violation(violation_type: str, track_id: int, image_path: str):
    conn = get_connection()
    cursor = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Prevent duplicate violation logging for the same track_id and violation_type
    cursor.execute("SELECT id FROM violations WHERE track_id = ? AND violation_type = ?", (track_id, violation_type))
    if not cursor.fetchone():
        cursor.execute("""
            INSERT INTO violations (violation_type, track_id, timestamp, image_path)
            VALUES (?, ?, ?, ?)
        """, (violation_type, track_id, timestamp, image_path))
        conn.commit()
    conn.close()

# Fetching Functions (Returns Pandas DataFrames)
def get_detections_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM detections ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_tracking_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM tracking ORDER BY entry_time DESC", conn)
    conn.close()
    return df

def get_plates_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM plates ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_violations_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM violations ORDER BY timestamp DESC", conn)
    conn.close()
    return df

# Run initialization upon import
init_db()
