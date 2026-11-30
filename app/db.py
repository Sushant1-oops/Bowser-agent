import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone

from . import config

_lock = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _q(sql, params=(), fetch=False):
    with _lock, closing(sqlite3.connect(config.DB_PATH)) as c:
        c.row_factory = sqlite3.Row
        cur = c.execute(sql, params)
        c.commit()
        return [dict(r) for r in cur.fetchall()] if fetch else None


def init():
    _q("""CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY, instruction TEXT, status TEXT, created_at TEXT,
        completed_at TEXT, final_result TEXT, error TEXT)""")
    _q("""CREATE TABLE IF NOT EXISTS action_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, action_name TEXT,
        arguments TEXT, result_summary TEXT, success INTEGER, timestamp TEXT)""")


def create_task(tid, instruction):
    _q("INSERT INTO tasks (id, instruction, status, created_at) VALUES (?,?,?,?)",
       (tid, instruction, "running", _now()))


def finish_task(tid, status, result=None, error=None):
    _q("UPDATE tasks SET status=?, completed_at=?, final_result=?, error=? WHERE id=?",
       (status, _now(), result, error, tid))


def set_status(tid, status):
    _q("UPDATE tasks SET status=? WHERE id=?", (status, tid))


def log_action(tid, name, args, summary, ok):
    _q("INSERT INTO action_logs (task_id, action_name, arguments, result_summary, success, timestamp) "
       "VALUES (?,?,?,?,?,?)", (tid, name, json.dumps(args), summary, int(ok), _now()))


def list_tasks():
    return _q("SELECT * FROM tasks ORDER BY created_at DESC LIMIT 50", fetch=True)


def get_task(tid):
    rows = _q("SELECT * FROM tasks WHERE id=?", (tid,), fetch=True)
    return rows[0] if rows else None


def get_logs(tid):
    return _q("SELECT * FROM action_logs WHERE task_id=? ORDER BY id", (tid,), fetch=True)
