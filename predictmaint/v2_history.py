"""Local, explicit snapshot storage (no raw sensor input)."""
import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

class History:
    def __init__(self,path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY, created TEXT NOT NULL, subset TEXT NOT NULL, model TEXT NOT NULL, source TEXT NOT NULL, warning REAL NOT NULL, critical REAL NOT NULL, rows TEXT NOT NULL)")
    def save(self, subset, model, source, warning, critical, rows):
        with sqlite3.connect(self.path) as db:
            cur = db.execute("INSERT INTO snapshots(created,subset,model,source,warning,critical,rows) VALUES(?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(),subset,model,source,warning,critical,json.dumps(rows,allow_nan=False)))
            return cur.lastrowid
    def list(self):
        with sqlite3.connect(self.path) as db:
            db.row_factory=sqlite3.Row
            return [dict(r) for r in db.execute("SELECT id,created,subset,model,source,warning,critical FROM snapshots ORDER BY id DESC LIMIT 100")]
    def get(self,id):
        with sqlite3.connect(self.path) as db:
            db.row_factory=sqlite3.Row
            row=db.execute("SELECT * FROM snapshots WHERE id=?",(id,)).fetchone()
        if row is None:
            return None
        result=dict(row)
        result["rows"]=json.loads(result["rows"])
        return result

def classify(rul, warning, critical):
    return "Critical" if rul <= critical else "Watch" if rul <= warning else "Normal"
