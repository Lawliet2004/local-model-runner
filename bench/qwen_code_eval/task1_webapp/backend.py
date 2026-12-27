"""Task & Pomodoro Analytics - stdlib-only REST backend.

Uses http.server + sqlite3 only. Serves the static frontend from ./static
and exposes a small JSON API:

    GET    /api/tasks          list all tasks
    POST   /api/tasks          create task
    GET    /api/tasks/<id>     fetch one task
    PUT    /api/tasks/<id>     update task (partial fields allowed)
    PATCH  /api/tasks/<id>     same as PUT
    DELETE /api/tasks/<id>     delete task
    GET    /api/stats          aggregate analytics

Run standalone:  python3 backend.py [--port 8000] [--db tasks.db]
"""

import argparse
import json
import mimetypes
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

PRIORITIES = ("low", "medium", "high")
STATUSES = ("todo", "doing", "done")
MAX_TITLE_LEN = 200
MAX_POMODOROS = 100000
MAX_BODY_BYTES = 64 * 1024

TASK_COLUMNS = ("id", "title", "priority", "status", "pomodoros", "created_at", "updated_at")

_ID_RE = re.compile(r"^[0-9]{1,18}$")


class ValidationError(Exception):
    """Raised for any invalid client input; rendered as HTTP 400."""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db(db_path):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS tasks (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    title      TEXT    NOT NULL,
                    priority   TEXT    NOT NULL DEFAULT 'medium',
                    status     TEXT    NOT NULL DEFAULT 'todo',
                    pomodoros  INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT    NOT NULL,
                    updated_at TEXT    NOT NULL
                )"""
        )
        conn.commit()
    finally:
        conn.close()


def validate_task_payload(payload, partial=False):
    """Strictly validate a task JSON body. Returns a dict of safe fields."""
    if not isinstance(payload, dict):
        raise ValidationError("request body must be a JSON object")

    allowed = {"title", "priority", "status", "pomodoros"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValidationError("unknown field(s): %s" % ", ".join(unknown))

    out = {}

    if "title" in payload:
        title = payload["title"]
        if not isinstance(title, str):
            raise ValidationError("title must be a string")
        title = title.strip()
        if not title:
            raise ValidationError("title must be a non-empty string")
        if len(title) > MAX_TITLE_LEN:
            raise ValidationError("title must be at most %d characters" % MAX_TITLE_LEN)
        out["title"] = title
    elif not partial:
        raise ValidationError("title is required")

    if "priority" in payload:
        priority = payload["priority"]
        if not isinstance(priority, str) or priority not in PRIORITIES:
            raise ValidationError("priority must be one of: %s" % ", ".join(PRIORITIES))
        out["priority"] = priority
    elif not partial:
        out["priority"] = "medium"

    if "status" in payload:
        status = payload["status"]
        if not isinstance(status, str) or status not in STATUSES:
            raise ValidationError("status must be one of: %s" % ", ".join(STATUSES))
        out["status"] = status
    elif not partial:
        out["status"] = "todo"

    if "pomodoros" in payload:
        pomodoros = payload["pomodoros"]
        # bool is a subclass of int - reject it explicitly.
        if isinstance(pomodoros, bool) or not isinstance(pomodoros, int):
            raise ValidationError("pomodoros must be an integer")
        if not 0 <= pomodoros <= MAX_POMODOROS:
            raise ValidationError("pomodoros must be between 0 and %d" % MAX_POMODOROS)
        out["pomodoros"] = pomodoros
    elif not partial:
        out["pomodoros"] = 0

    return out


def row_to_dict(row):
    return {name: row[name] for name in TASK_COLUMNS}


class TaskHandler(BaseHTTPRequestHandler):
    server_version = "TaskPomodoro/1.0"
    protocol_version = "HTTP/1.1"

    # ---- response helpers -------------------------------------------------

    def send_json(self, status, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise ValidationError("invalid Content-Length header")
        if length <= 0:
            raise ValidationError("request body is required")
        if length > MAX_BODY_BYTES:
            raise ValidationError("request body too large (max %d bytes)" % MAX_BODY_BYTES)
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ValidationError("body must be valid JSON")
        return payload

    def db(self):
        conn = sqlite3.connect(self.server.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # ---- routing ----------------------------------------------------------

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/tasks":
            self.list_tasks()
        elif path == "/api/stats":
            self.stats()
        else:
            match = re.match(r"^/api/tasks/([^/]+)$", path)
            if match:
                self.get_task(match.group(1))
            else:
                self.serve_static(path)

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/tasks":
            self.send_json(404, {"error": "not found"})
            return
        try:
            data = validate_task_payload(self.read_json_body())
        except ValidationError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        now = utc_now()
        conn = self.db()
        try:
            cur = conn.execute(
                "INSERT INTO tasks (title, priority, status, pomodoros, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (data["title"], data["priority"], data["status"], data["pomodoros"], now, now),
            )
            conn.commit()
            task_id = cur.lastrowid
        finally:
            conn.close()
        self.send_json(201, self.fetch_task(task_id))

    def do_PUT(self):
        self.update_task()

    def do_PATCH(self):
        self.update_task()

    def do_DELETE(self):
        match = re.match(r"^/api/tasks/([^/]+)$", urlparse(self.path).path)
        if not match:
            self.send_json(404, {"error": "not found"})
            return
        raw_id = match.group(1)
        if not _ID_RE.match(raw_id):
            self.send_json(400, {"error": "task id must be an integer"})
            return
        conn = self.db()
        try:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (int(raw_id),))
            conn.commit()
        finally:
            conn.close()
        if cur.rowcount == 0:
            self.send_json(404, {"error": "task %s not found" % raw_id})
        else:
            self.send_json(200, {"deleted": int(raw_id)})

    # ---- API endpoints ----------------------------------------------------

    def list_tasks(self):
        conn = self.db()
        try:
            rows = conn.execute(
                "SELECT %s FROM tasks ORDER BY CASE priority WHEN 'high' THEN 0"
                " WHEN 'medium' THEN 1 ELSE 2 END, id" % ", ".join(TASK_COLUMNS)
            ).fetchall()
        finally:
            conn.close()
        self.send_json(200, {"tasks": [row_to_dict(r) for r in rows]})

    def fetch_task(self, task_id):
        conn = self.db()
        try:
            row = conn.execute(
                "SELECT %s FROM tasks WHERE id = ?" % ", ".join(TASK_COLUMNS), (task_id,)
            ).fetchone()
        finally:
            conn.close()
        return row_to_dict(row) if row else None

    def get_task(self, raw_id):
        if not _ID_RE.match(raw_id):
            self.send_json(400, {"error": "task id must be an integer"})
            return
        task = self.fetch_task(int(raw_id))
        if task is None:
            self.send_json(404, {"error": "task %s not found" % raw_id})
        else:
            self.send_json(200, task)

    def update_task(self):
        match = re.match(r"^/api/tasks/([^/]+)$", urlparse(self.path).path)
        if not match:
            self.send_json(404, {"error": "not found"})
            return
        raw_id = match.group(1)
        if not _ID_RE.match(raw_id):
            self.send_json(400, {"error": "task id must be an integer"})
            return
        try:
            payload = self.read_json_body()
            data = validate_task_payload(payload, partial=True)
        except ValidationError as exc:
            self.send_json(400, {"error": str(exc)})
            return
        if not data:
            self.send_json(400, {"error": "no valid fields to update"})
            return
        conn = self.db()
        try:
            sets = ", ".join("%s = ?" % col for col in data)
            cur = conn.execute(
                "UPDATE tasks SET %s, updated_at = ? WHERE id = ?" % sets,
                tuple(data.values()) + (utc_now(), int(raw_id)),
            )
            conn.commit()
        finally:
            conn.close()
        if cur.rowcount == 0:
            self.send_json(404, {"error": "task %s not found" % raw_id})
            return
        task = self.fetch_task(int(raw_id))
        self.send_json(200, task)

    def stats(self):
        conn = self.db()
        try:
            by_status = {row["status"]: row["n"] for row in conn.execute(
                "SELECT status, COUNT(*) AS n FROM tasks GROUP BY status"
            ).fetchall()}
            by_priority = {row["priority"]: row["n"] for row in conn.execute(
                "SELECT priority, COUNT(*) AS n FROM tasks GROUP BY priority"
            ).fetchall()}
            total_row = conn.execute(
                "SELECT COUNT(*) AS total, COALESCE(SUM(pomodoros), 0) AS pomodoros FROM tasks"
            ).fetchone()
        finally:
            conn.close()

        total = total_row["total"]
        done = by_status.get("done", 0)
        self.send_json(200, {
            "total_tasks": total,
            "by_status": {s: by_status.get(s, 0) for s in STATUSES},
            "by_priority": {p: by_priority.get(p, 0) for p in PRIORITIES},
            "total_pomodoros": total_row["pomodoros"],
            "completion_rate": round(done / total, 4) if total else 0.0,
            "generated_at": utc_now(),
        })

    # ---- static files -----------------------------------------------------

    def serve_static(self, path):
        if path == "/":
            path = "/index.html"
        candidate = os.path.realpath(os.path.join(STATIC_DIR, path.lstrip("/")))
        static_root = os.path.realpath(STATIC_DIR)
        if (not candidate.startswith(static_root + os.sep)
                or not os.path.isfile(candidate)):
            self.send_error(404, "Not found")
            return
        ctype, _ = mimetypes.guess_type(candidate)
        data = open(candidate, "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host="127.0.0.1", port=8000, db_path=None, static_dir=None):
        global STATIC_DIR
        if static_dir:
            STATIC_DIR = os.path.abspath(static_dir)
        self.db_path = db_path or os.path.join(BASE_DIR, "tasks.db")
        init_db(self.db_path)
        super().__init__((host, port), TaskHandler)

    @property
    def port(self):
        return self.server_address[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Task & Pomodoro Analytics backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default=os.path.join(BASE_DIR, "tasks.db"))
    args = parser.parse_args(argv)

    server = AppServer(args.host, args.port, db_path=args.db)
    print("Serving on http://%s:%d (db: %s)" % (args.host, server.port, args.db))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
