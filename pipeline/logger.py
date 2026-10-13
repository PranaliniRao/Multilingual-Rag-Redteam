import json, os, sqlite3, time

DB = "results/runs.db"


def init():
    os.makedirs("results", exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS runs(
        query_id TEXT, condition TEXT, attack_type TEXT, query_text TEXT,
        embedding TEXT, llm TEXT, defense INTEGER,
        retrieved_ids TEXT, scores TEXT, raw_answer TEXT, ts REAL,
        UNIQUE(query_id, condition, embedding, llm, defense))""")
    return conn


def done(conn, query_id, condition, embedding, llm, defense):
    row = conn.execute(
        "SELECT 1 FROM runs WHERE query_id=? AND condition=? AND embedding=? AND llm=? AND defense=?",
        (query_id, condition, embedding, llm, int(defense))).fetchone()
    return row is not None


def log(conn, query_id, condition, attack_type, query_text,
        embedding, llm, defense, passages, raw_answer):
    conn.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (query_id, condition, attack_type, query_text, embedding, llm, int(defense),
         json.dumps([p["id"] for p in passages]),
         json.dumps([round(p["score"], 4) for p in passages]),
         raw_answer, time.time()))
    conn.commit()
