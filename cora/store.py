import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from secrets import token_urlsafe

from cora.seed import seed_state


def now():
    return datetime.now(timezone.utc).isoformat()


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


class Store:
    """Small-demo JSON aggregate, serialized by SQLite BEGIN IMMEDIATE.

    Order state, sessions, proposals, and audit events commit together. No network
    or inference happens while this lock is held. SQLite supports process restarts.
    """

    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript("""
                CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL, event TEXT NOT NULL);
            """)
            c.execute("INSERT OR IGNORE INTO state VALUES (1, ?)", (json.dumps(seed_state()),))

    def connect(self):
        c = sqlite3.connect(self.path, timeout=30, factory=ClosingConnection)
        c.row_factory = sqlite3.Row
        return c

    @contextmanager
    def transaction(self):
        c = self.connect()
        try:
            c.execute("BEGIN IMMEDIATE")
            state = json.loads(c.execute("SELECT data FROM state WHERE id=1").fetchone()[0])
            yield c, state
            c.execute("UPDATE state SET data=? WHERE id=1", (json.dumps(state),))
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    def create_session(self):
        session = {"id": token_urlsafe(32), "user_id": None, "pending": None,
                   "history": [], "turn": 0, "created_at": now()}
        with self.connect() as c:
            self.save_session(c, session)
        return session

    @staticmethod
    def session(c, sid):
        row = c.execute("SELECT data FROM sessions WHERE id=?", (sid,)).fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def save_session(c, session):
        c.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?)",
                  (session["id"], json.dumps(session)))

    @staticmethod
    def log(c, sid, action, decision, reasons=None, arguments=None, **extra):
        event = {"action": action, "decision": decision, "reasons": reasons or [],
                 "arguments": arguments or {}, **extra}
        c.execute("INSERT INTO audit(session_id,timestamp,event) VALUES (?,?,?)",
                  (sid, now(), json.dumps(event)))

    def events(self, sid):
        with self.connect() as c:
            return [{"id": r["id"], "timestamp": r["timestamp"], **json.loads(r["event"])}
                    for r in c.execute("SELECT * FROM audit WHERE session_id=? ORDER BY id", (sid,))]
