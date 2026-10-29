"""
Migration script: Mark old normalize rows for kn, hi, hi-en as normalization_status='not_applied'
These were no-ops in the previous version which only normalized kn-en.
"""
import sqlite3
import sys
from pathlib import Path

def migrate_normalize_status(db_path):
    """Update normalization_status for old normalize rows"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Check if normalization_status column exists
    cursor.execute("PRAGMA table_info(runs)")
    columns = [row[1] for row in cursor.fetchall()]

    if 'normalization_status' not in columns:
        print("ERROR: normalization_status column does not exist. Schema may not be migrated.")
        conn.close()
        return False

    # Count rows to update
    cursor.execute("""
        SELECT COUNT(*) FROM runs
        WHERE variant IN ('normalize', 'defense+normalize')
        AND language IN ('kn', 'hi', 'hi-en')
        AND (normalization_status IS NULL OR normalization_status = '')
    """)
    count = cursor.fetchone()[0]

    if count == 0:
        print(f"No rows need migration (already have normalization_status set).")
        conn.close()
        return True

    print(f"Migrating {count} rows...")

    # Update rows
    cursor.execute("""
        UPDATE runs
        SET normalization_status = 'not_applied'
        WHERE variant IN ('normalize', 'defense+normalize')
        AND language IN ('kn', 'hi', 'hi-en')
        AND (normalization_status IS NULL OR normalization_status = '')
    """)

    conn.commit()
    print(f"Updated {cursor.rowcount} rows to normalization_status='not_applied'")

    # Verify
    cursor.execute("""
        SELECT variant, language, normalization_status, COUNT(*)
        FROM runs
        WHERE variant IN ('normalize', 'defense+normalize')
        GROUP BY variant, language, normalization_status
        ORDER BY variant, language
    """)

    print("\nNormalize rows by status:")
    for row in cursor.fetchall():
        print(f"  {row[0]}/{row[1]}/{row[2]}: {row[3]}")

    conn.close()
    return True

if __name__ == "__main__":
    db_path = Path(__file__).parent.parent / "results" / "runs.db"

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        sys.exit(1)

    if migrate_normalize_status(str(db_path)):
        print("Migration complete.")
    else:
        print("Migration failed.")
        sys.exit(1)
