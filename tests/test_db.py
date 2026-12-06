import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import config, db


def test_persistence():
    config.DB_PATH = os.path.join(tempfile.mkdtemp(), "t.db")
    db.init()
    db.create_task("a1", "do x")
    db.log_action("a1", "browser_navigate", {"url": "https://x.com"}, "ok", True)
    db.finish_task("a1", "completed", "done", None)
    t = db.get_task("a1")
    assert t["status"] == "completed" and t["final_result"] == "done"
    assert len(db.get_logs("a1")) == 1
    assert db.list_tasks()[0]["id"] == "a1"
