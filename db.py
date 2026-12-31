import sqlite3
mode = 2
conn = sqlite3.connect("storage/metadata/dres.db")
conn.row_factory = sqlite3.Row

cursor = conn.cursor()
if mode == 1:
    cursor.execute("""
        SELECT
            frame_id,
            image_path,
            caption,
            objects,
            actions,
            attributes
        FROM frames
        WHERE
            caption IS NULL OR TRIM(caption) = ''
            OR objects IS NULL OR TRIM(objects) = ''
            OR actions IS NULL OR TRIM(actions) = ''
            OR attributes IS NULL OR TRIM(attributes) = ''
    """)
else:
    cursor.execute("""
        SELECT *
        FROM frames
        WHERE filename = '09_2868.jpg'
        LIMIT 1
    """)

rows = cursor.fetchall()

if rows:
    for index, row in enumerate(rows, start=1):
        print(f"\n{'=' * 80}")
        print(f"TOP {index}")
        print("=" * 80)

        for key in row.keys():
            print(f"{key}: {row[key]}")
else:
    print("No images found")

conn.close()
