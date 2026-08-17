import json
import sqlite3
import time
import uuid

DB_PATH = "onirarag_history.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Sessions Table
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT,
            timestamp TEXT
        )
    """)

    # Messages Table
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            role TEXT,
            content TEXT,
            traces TEXT,
            created_at REAL,
            FOREIGN KEY (session_id) REFERENCES sessions (id)
        )
    """)

    # Vector Audit Table
    c.execute("""
        CREATE TABLE IF NOT EXISTS vector_audit (
            id TEXT PRIMARY KEY,
            query TEXT,
            matches INTEGER,
            timestamp TEXT
        )
    """)

    conn.commit()
    conn.close()

# --- Session Operations ---


def get_all_sessions():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, title, timestamp FROM sessions ORDER BY timestamp ASC")
    rows = c.fetchall()
    conn.close()

    sessions = {}
    for r in rows:
        sessions[r[0]] = {"title": r[1], "timestamp": r[2], "messages": []}
    return sessions


def save_session(session_id: str, title: str, timestamp: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO sessions (id, title, timestamp) VALUES (?, ?, ?)",
              (session_id, title, timestamp))
    conn.commit()
    conn.close()


def delete_session(session_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()

# --- Message Operations ---


def get_messages_for_session(session_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, content, traces FROM messages WHERE session_id = ? ORDER BY created_at ASC", (session_id,))
    rows = c.fetchall()
    conn.close()

    msgs = []
    for r in rows:
        item = {"role": r[0], "content": r[1]}
        if r[2]:
            item["traces"] = json.loads(r[2])
        msgs.append(item)
    return msgs


def save_message(session_id: str, role: str, content: str, traces=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    trace_str = json.dumps(traces) if traces else None
    c.execute(
        "INSERT INTO messages (id, session_id, role, content, traces, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (str(uuid.uuid4())[:8], session_id,
         role, content, trace_str, time.time())
    )
    conn.commit()
    conn.close()

# --- Vector Audit Operations ---


def get_vector_audit_logs():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id, query, matches, timestamp FROM vector_audit ORDER BY rowid ASC")
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "query": r[1], "matches": r[2], "timestamp": r[3]} for r in rows]


def save_vector_audit(query: str, matches: int, timestamp: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    audit_id = str(uuid.uuid4())[:8]
    c.execute("INSERT INTO vector_audit (id, query, matches, timestamp) VALUES (?, ?, ?, ?)",
              (audit_id, query, matches, timestamp))
    conn.commit()
    conn.close()


def delete_vector_audit(audit_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM vector_audit WHERE id = ?", (audit_id,))
    conn.commit()
    conn.close()


def clear_all_vector_audits():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM vector_audit")
    conn.commit()
    conn.close()
