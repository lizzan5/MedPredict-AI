
import sqlite3
from datetime import datetime
from pathlib import Path

# Database file location
DB_PATH = Path(__file__).resolve().parent / "predictions.db"


# Create database and table
def initialize_database():

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symptoms TEXT NOT NULL,
                disease TEXT NOT NULL,
                score REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)

        conn.commit()


# Save prediction
def save_prediction(symptoms, disease, score):

    symptom_text = ", ".join(symptoms)

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO predictions
            (symptoms, disease, score, timestamp)
            VALUES (?, ?, ?, ?)
        """, (
            symptom_text,
            disease,
            score,
            timestamp
        ))

        conn.commit()


# Retrieve prediction history
def get_history():

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM predictions
            ORDER BY id DESC
        """)

        records = cursor.fetchall()

    return records


# Delete prediction history
def clear_history():

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("DELETE FROM predictions")

        conn.commit()


# Test database creation
if __name__ == "__main__":

    initialize_database()

    print("Database created successfully!")

    print("\nPrediction history:")

    for record in get_history():
        print(record)
