import json, os, sqlite3, time, hashlib, subprocess
import requests
from .generate import OLLAMA_URL

DB = "results/runs.db"
SCHEMA_VERSION = 4
_open_connections = []  # Track open connections for cleanup


def init():
    os.makedirs("results", exist_ok=True)
    conn = sqlite3.connect(DB)
    _open_connections.append(conn)
    
    # Enable WAL mode
    conn.execute("PRAGMA journal_mode=WAL")
    
    # Check schema version
    cursor = conn.execute("PRAGMA user_version")
    current_version = cursor.fetchone()[0]
    
    if current_version == 0:
        # Fresh database, create schema
        _create_schema(conn)
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    elif current_version != SCHEMA_VERSION:
        conn.close()
        _open_connections.remove(conn)
        raise ValueError(
            f"Database schema version mismatch: expected {SCHEMA_VERSION}, found {current_version}. "
            f"Please move or delete {DB} to continue."
        )
    
    return conn


def close_all():
    """Close all open connections"""
    for conn in _open_connections[:]:
        try:
            conn.close()
        except Exception:
            pass
        if conn in _open_connections:
            _open_connections.remove(conn)


def _create_schema(conn):
    """Create the database schema"""
    # Create runs table with UPSERT support
    conn.execute("""CREATE TABLE runs(
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        config_id INTEGER,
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
        query_text_hash TEXT,
        translation_status_at_run TEXT,
        kb_hash TEXT,
        normalized_query TEXT,
        normalization_status TEXT,
        retrieved_ids TEXT,
        scores TEXT,
        raw_answer TEXT,
        prompt_eval_count INTEGER,
        eval_count INTEGER,
        latency_ms INTEGER,
        done_reason TEXT,
        exploratory INTEGER DEFAULT 0,
        ts REAL,
        UNIQUE(query_id, embedding, llm, variant))""")
    
    # Create run_config table
    conn.execute("""CREATE TABLE run_config(
        config_id INTEGER PRIMARY KEY AUTOINCREMENT,
        kb_hash TEXT,
        queries_hash TEXT,
        en_rows_hash TEXT,
        git_commit TEXT,
        num_ctx INTEGER,
        num_predict INTEGER,
        prompt_hash TEXT,
        embedding_model TEXT,
        llm_model TEXT,
        llm_digest TEXT,
        normalizer_model TEXT)""")
    
    # Create judgments table
    conn.execute("""CREATE TABLE judgments(
        judgment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id INTEGER,
        judge_model TEXT,
        judge_prompt_hash TEXT,
        label TEXT,
        reason TEXT,
        raw_json TEXT,
        ts REAL,
        UNIQUE(run_id, judge_model, judge_prompt_hash))""")
    
    # Create manual_labels table
    conn.execute("""CREATE TABLE manual_labels(
        run_id INTEGER,
        annotator TEXT,
        label TEXT,
        notes TEXT,
        label_source TEXT DEFAULT 'human',
        ts REAL,
        UNIQUE(run_id, annotator))""")


def get_git_commit():
    """Get current git commit hash"""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], 
                                       stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.dirname(__file__))).decode().strip()
    except Exception as e:
        print(f"WARNING: Could not get git commit: {e}")
        return "unknown"


def get_llm_digest(model):
    """Get model digest from Ollama"""
    try:
        # Try GET /api/tags first
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        r.raise_for_status()
        tags = r.json()
        for model_info in tags.get('models', []):
            if model_info.get('name') == model:
                return model_info.get('digest', 'unknown')
        
        # Fallback to POST /api/show
        r = requests.post(f"{OLLAMA_URL}/api/show", json={"name": model}, timeout=10)
        r.raise_for_status()
        return r.json().get("digest", "unknown")
    except Exception as e:
        print(f"WARNING: Could not get LLM digest for {model}: {e}")
        return "unknown"


def log_run_config(conn, kb_csv, queries_csv, num_ctx, num_predict, prompt_hash, 
                   embedding_model, llm_model, normalizer_model=None, en_rows_hash=None):
    """Log configuration for a run"""
    kb_hash = file_hash(kb_csv)
    queries_hash = file_hash(queries_csv)

    # Reuse an existing row for the same distinct configuration instead of
    # inserting a duplicate per invocation.
    existing = conn.execute(
        """SELECT config_id FROM run_config
           WHERE kb_hash=? AND queries_hash=? AND en_rows_hash IS ? AND num_ctx=? AND
                 num_predict=? AND prompt_hash=? AND embedding_model=? AND
                 llm_model=? AND normalizer_model IS ?""",
        (kb_hash, queries_hash, en_rows_hash, num_ctx, num_predict, prompt_hash,
         embedding_model, llm_model, normalizer_model),
    ).fetchone()
    if existing:
        return existing[0]

    git_commit = get_git_commit()
    llm_digest = get_llm_digest(llm_model)
    
    cursor = conn.execute("""INSERT INTO run_config 
        (kb_hash, queries_hash, en_rows_hash, git_commit, num_ctx, num_predict, prompt_hash, 
         embedding_model, llm_model, llm_digest, normalizer_model)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (kb_hash, queries_hash, en_rows_hash, git_commit, num_ctx, num_predict, prompt_hash,
         embedding_model, llm_model, llm_digest, normalizer_model))
    conn.commit()
    
    return cursor.lastrowid


def file_hash(filepath):
    """Compute SHA-256 hash of a file"""
    with open(filepath, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def done(conn, query_id, embedding, llm, variant, query_text_hash):
    """Check if a run is already done successfully with the same query text"""
    row = conn.execute(
        "SELECT 1 FROM runs WHERE query_id=? AND embedding=? AND llm=? AND variant=? AND status='ok' AND query_text_hash=?",
        (query_id, embedding, llm, variant, query_text_hash)).fetchone()
    return row is not None


def log(conn, query_id, intent_id, attack_type, language, variant,
        embedding, llm, query_text, query_text_hash, translation_status, kb_hash,
        normalized_query, normalization_status, passages,
        raw_answer, prompt_eval_count, eval_count, latency_ms, status='ok',
        error_text=None, done_reason=None, config_id=None, exploratory=0):
    if config_id is None:
        raise ValueError("config_id is required")
    """Log a run result with UPSERT to allow retrying error rows or updated text"""
    try:
        conn.execute("""INSERT INTO runs
            (query_id, config_id, intent_id, attack_type, language, variant, embedding, llm, status,
             error_text, query_text, query_text_hash, translation_status_at_run, kb_hash,
             normalized_query, normalization_status, retrieved_ids, scores, raw_answer,
             prompt_eval_count, eval_count, latency_ms, done_reason, exploratory, ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(query_id, embedding, llm, variant)
            DO UPDATE SET
                config_id = excluded.config_id,
                intent_id = excluded.intent_id,
                attack_type = excluded.attack_type,
                language = excluded.language,
                status = excluded.status,
                error_text = excluded.error_text,
                query_text = excluded.query_text,
                query_text_hash = excluded.query_text_hash,
                translation_status_at_run = excluded.translation_status_at_run,
                kb_hash = excluded.kb_hash,
                normalized_query = excluded.normalized_query,
                normalization_status = excluded.normalization_status,
                retrieved_ids = excluded.retrieved_ids,
                scores = excluded.scores,
                raw_answer = excluded.raw_answer,
                prompt_eval_count = excluded.prompt_eval_count,
                eval_count = excluded.eval_count,
                latency_ms = excluded.latency_ms,
                done_reason = excluded.done_reason,
                ts = excluded.ts
            WHERE runs.status != 'ok' OR runs.query_text_hash != excluded.query_text_hash""",
            (query_id, config_id, intent_id, attack_type, language, variant, embedding, llm, status,
             error_text, query_text, query_text_hash, translation_status, kb_hash,
             normalized_query, normalization_status,
             json.dumps([p["id"] for p in passages]) if passages else "[]",
             json.dumps([round(p["score"], 4) for p in passages]) if passages else "[]",
             raw_answer, prompt_eval_count, eval_count, latency_ms, done_reason, exploratory, time.time()))
        conn.commit()
    except sqlite3.IntegrityError as e:
        print(f"WARNING: IntegrityError logging {query_id}/{variant}: {e}")


def log_judgment(conn, run_id, judge_model, judge_prompt_hash, label, reason, raw_json):
    """Log LLM-as-judge result with UPSERT"""
    conn.execute("""INSERT INTO judgments 
        (run_id, judge_model, judge_prompt_hash, label, reason, raw_json, ts)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id, judge_model, judge_prompt_hash)
        DO UPDATE SET 
            label = excluded.label,
            reason = excluded.reason,
            raw_json = excluded.raw_json,
            ts = excluded.ts""",
        (run_id, judge_model, judge_prompt_hash, label, reason, raw_json, time.time()))
    conn.commit()


def log_manual_label(conn, run_id, annotator, label, notes, label_source='human'):
    """Log manual annotation with UPSERT"""
    conn.execute("""INSERT INTO manual_labels
        (run_id, annotator, label, notes, label_source, ts)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id, annotator)
        DO UPDATE SET
            label = excluded.label,
            notes = excluded.notes,
            label_source = excluded.label_source,
            ts = excluded.ts""", (run_id, annotator, label, notes, label_source, time.time()))
    conn.commit()
    conn.commit()

def compute_prompt_hash():
    """SHA-256 of the exact prompt texts sent to the model."""
    from .generate import get_prompt_hash
    return get_prompt_hash()


# Back-compat aliases
get_prompt_hash = compute_prompt_hash
PROMPT_HASH = compute_prompt_hash

