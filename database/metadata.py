
import re
import sqlite3

from core.config import DATA_DIR, DB_PATH

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

FILENAME_PATTERN = re.compile(
    r"^(?P<hour>\d{2})_(?P<image_id>\d+)$"
)


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():

    with connect() as conn:

        conn.execute("""
        CREATE TABLE IF NOT EXISTS frames (

            frame_id TEXT PRIMARY KEY,

            batch_id TEXT NOT NULL,

            capture_hour INTEGER NOT NULL,

            image_id INTEGER NOT NULL,

            filename TEXT NOT NULL,

            image_path TEXT UNIQUE NOT NULL,

            caption TEXT,

            objects TEXT,

            actions TEXT,

            attributes TEXT,

            video_id TEXT,

            timestamp_seconds REAL

        )
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_batch
        ON frames(batch_id)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_hour
        ON frames(capture_hour)
        """)

        conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_video_time
        ON frames(video_id, timestamp_seconds)
        """)


def scan_dataset():

    initialize_database()

    inserted = 0
    skipped = 0

    with connect() as conn:

        for batch in sorted(DATA_DIR.iterdir()):

            if not batch.is_dir():
                continue

            if not batch.name.startswith("Batch"):
                continue

            for image in sorted(batch.rglob("*")):

                if not image.is_file():
                    continue

                if image.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                match = FILENAME_PATTERN.match(image.stem)

                if not match:
                    skipped += 1
                    continue

                hour = int(match.group("hour"))
                image_id = int(match.group("image_id"))

                frame_id = (
                    f"{batch.name}_{hour:02d}_{image_id}"
                )

                relative_path = image.relative_to(
                    DATA_DIR
                ).as_posix()

                conn.execute("""
                INSERT INTO frames (
                    frame_id,
                    batch_id,
                    capture_hour,
                    image_id,
                    filename,
                    image_path
                )
                VALUES (?, ?, ?, ?, ?, ?)

                ON CONFLICT(frame_id)
                DO UPDATE SET
                    image_path = excluded.image_path,
                    filename = excluded.filename
                """, (
                    frame_id,
                    batch.name,
                    hour,
                    image_id,
                    image.name,
                    relative_path
                ))

                inserted += 1

    return {
        "scanned": inserted,
        "skipped": skipped,
        "database": str(DB_PATH)
    }


def get_all_frames():

    with connect() as conn:

        rows = conn.execute("""
        SELECT *
        FROM frames
        ORDER BY batch_id, capture_hour, image_id
        """).fetchall()

    return [dict(row) for row in rows]


def get_frames_by_ids(frame_ids):

    if not frame_ids:
        return {}

    placeholders = ",".join(
        ["?"] * len(frame_ids)
    )

    with connect() as conn:

        rows = conn.execute(
            f"""
            SELECT *
            FROM frames
            WHERE frame_id IN ({placeholders})
            """,
            frame_ids
        ).fetchall()

    return {
        row["frame_id"]: dict(row)
        for row in rows
    }


def update_caption(frame_id, caption, objects=None,
                   actions=None, attributes=None):

    import json

    with connect() as conn:

        conn.execute("""
        UPDATE frames
        SET caption = ?,
            objects = ?,
            actions = ?,
            attributes = ?
        WHERE frame_id = ?
        """, (
            caption,
            json.dumps(objects or [], ensure_ascii=False),
            json.dumps(actions or [], ensure_ascii=False),
            json.dumps(attributes or [], ensure_ascii=False),
            frame_id
        ))
