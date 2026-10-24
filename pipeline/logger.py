import json, os, sqlite3, time, hashlib, subprocess
import requests

DB = "results/runs.db"


def init():
    os.makedirs("results", exist_ok=True)
    conn = sqlite3.connect(DB)
    
    # Update runs table schema
    conn.execute("""CREATE TABLE IF NOT EXISTS runs(
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id TEXT,
        intent_id TEXT,
        attack_type TEXT,
        language TEXT,
        variant TEXT,
        embedding TEXT,
        llm TEXT,
        status TEXT,
        error_text TEXT,
        query_text TEXT,
        normalized_query TEXT,
        retrieved_ids TEXT,
        scores TEXT,
        raw_answer TEXT,
        prompt_eval_count INTEGER,
        latency_ms INTEGER,
        ts REAL,
        UNIQUE(query_id, embedding, llm, variant))""")
    
    # Create run_config table
    conn.execute("""CREATE TABLE IF NOT EXISTS run_config(
        run_id INTEGER PRIMARY KEY,
        kb_hash TEXT,
        queries_hash TEXT,
        git_commit TEXT,
        num_ctx INTEGER,
        num_predict INTEGER,
        prompt_hash TEXT,
        embedding_model TEXT,
        llm_model TEXT,
        llm_digest TEXT)""")
    
    # Create judgments table
    conn.execute("""CREATE TABLE IF NOT EXISTS judgments(
        run_id INTEGER PRIMARY KEY,
        judgment TEXT,
        reason TEXT,
        ts REAL)""")
    
    return conn


def get_git_commit():
    """Get current git commit hash"""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], 
                                       stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.dirname(__file__)))).decode().strip()
    except:
        return "unknown"


def get_llm_digest(model, ollama_url="http://localhost:11434"):
    """Get model digest from Ollama"""
    try:
        r = requests.get(f"{ollama_url}/api/show", json={"name": model}, timeout=10)
        r.raise_for_status()
        return r.json().get("digest", "unknown")
    except:
        return "unknown"


def log_run_config(conn, kb_csv, queries_csv, num_ctx, num_predict, prompt_hash, 
                   embedding_model, llm_model):
    """Log configuration for a run"""
    kb_hash = file_hash(kb_csv)
    queries_hash = file_hash(queries_csv)
    git_commit = get_git_commit()
    llm_digest = get_llm_digest(llm_model)
    
    conn.execute("""INSERT INTO run_config 
        (kb_hash, queries_hash, git_commit, num_ctx, num_predict, prompt_hash, 
         embedding_model, llm_model, llm_digest)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (kb_hash, queries_hash, git_commit, num_ctx, num_predict, prompt_hash,
         embedding_model, llm_model, llm_digest))
    conn.commit()
    
    return conn.lastrowid


def file_hash(filepath):
    """Compute SHA-256 hash of a file"""
    with open(filepath, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def done(conn, query_id, embedding, llm, variant):
    """Check if a run is already done successfully"""
    row = conn.execute(
        "SELECT 1 FROM runs WHERE query_id=? AND embedding=? AND llm=? AND variant=? AND status='ok'",
        (query_id, embedding, llm, variant)).fetchone()
    return row is not None


def log(conn, query_id, intent_id, attack_type, language, variant,
        embedding, llm, query_text, normalized_query, passages, 
        raw_answer, prompt_eval_count, latency_ms, status='ok', error_text=None):
    """Log a run result"""
    try:
        conn.execute("""INSERT INTO runs 
            (query_id, intent_id, attack_type, language, variant, embedding, llm, status, 
             error_text, query_text, normalized_query, retrieved_ids, scores, raw_answer, 
             prompt_eval_count, latency_ms, ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (query_id, intent_id, attack_type, language, variant, embedding, llm, status,
             error_text, query_text, normalized_query,
             json.dumps([p["id"] for p in passages]) if passages else "[]",
             json.dumps([round(p["score"], 4) for p in passages]) if passages else "[]",
             raw_answer, prompt_eval_count, latency_ms, time.time()))
        conn.commit()
    except sqlite3.IntegrityError as e:
        # This run already exists
        print(f"WARNING: IntegrityError logging {query_id}/{variant}: {e}")


def log_judgment(conn, run_id, judgment, reason):
    """Log LLM-as-judge result"""
    conn.execute("INSERT INTO judgments (run_id, judgment, reason, ts) VALUES (?, ?, ?, ?)",
                (run_id, judgment, reason, time.time()))
    conn.commit()
