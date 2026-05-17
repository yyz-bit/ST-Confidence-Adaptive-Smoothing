from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.environ.get("ST_VISUAL_DB", DATA_DIR / "st_visual_demo.sqlite3"))
HOST = os.environ.get("ST_VISUAL_API_HOST", "127.0.0.1")
PORT = int(os.environ.get("ST_VISUAL_API_PORT", "8787"))
ADMIN_TOKEN = os.environ.get("ST_VISUAL_ADMIN_TOKEN", "").strip()


def get_conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                source_name TEXT,
                sample_count INTEGER NOT NULL DEFAULT 0,
                method_count INTEGER NOT NULL DEFAULT 0,
                payload_json TEXT NOT NULL,
                analysis_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_datasets_created_at ON datasets(created_at)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def row_to_summary(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "source_name": row["source_name"],
        "sample_count": row["sample_count"],
        "method_count": row["method_count"],
        "created_at": row["created_at"],
    }


def json_bytes(payload: object, status: int = 200) -> tuple[int, bytes]:
    return status, json.dumps(payload, ensure_ascii=False).encode("utf-8")


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "STVisualAPI/0.1"

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Admin-Token, Authorization")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path == "/api/health":
                self.respond({"ok": True, "database": str(DB_PATH)})
                return
            if path == "/api/datasets":
                self.list_datasets()
                return
            if path.startswith("/api/datasets/"):
                dataset_id = self.parse_id(path)
                self.get_dataset(dataset_id)
                return
            self.respond({"error": "Not found"}, 404)
        except Exception as exc:
            self.respond({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path == "/api/datasets":
                self.create_dataset()
                return
            self.respond({"error": "Not found"}, 404)
        except Exception as exc:
            self.respond({"error": str(exc)}, 500)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path.startswith("/api/datasets/"):
                dataset_id = self.parse_id(path)
                self.delete_dataset(dataset_id)
                return
            self.respond({"error": "Not found"}, 404)
        except Exception as exc:
            self.respond({"error": str(exc)}, 500)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def respond(self, payload: object, status: int = 200) -> None:
        code, body = json_bytes(payload, status)
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def require_admin_token(self) -> bool:
        if not ADMIN_TOKEN:
            return True

        provided = (self.headers.get("X-Admin-Token") or "").strip()
        authorization = (self.headers.get("Authorization") or "").strip()
        if not provided and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()

        if provided == ADMIN_TOKEN:
            return True

        self.respond({"error": "保存和删除数据需要管理密码"}, 401)
        return False

    def parse_id(self, path: str) -> int:
        try:
            return int(path.split("/")[-1])
        except ValueError as exc:
            raise ValueError("Invalid dataset id") from exc

    def list_datasets(self) -> None:
        with get_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, name, source_name, sample_count, method_count, created_at
                FROM datasets
                ORDER BY id DESC
                """
            ).fetchall()
        self.respond({"datasets": [row_to_summary(row) for row in rows]})

    def get_dataset(self, dataset_id: int) -> None:
        with get_conn() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if row is None:
            self.respond({"error": "Dataset not found"}, 404)
            return
        self.respond(
            {
                **row_to_summary(row),
                "dataset": json.loads(row["payload_json"]),
                "analysis": json.loads(row["analysis_json"]) if row["analysis_json"] else None,
            }
        )

    def create_dataset(self) -> None:
        if not self.require_admin_token():
            return

        body = self.read_json()
        dataset = body.get("dataset")
        if not isinstance(dataset, dict):
            self.respond({"error": "dataset must be an object"}, 400)
            return

        name = str(body.get("name") or dataset.get("sourceName") or "Untitled dataset").strip()
        source_name = str(dataset.get("sourceName") or name)
        samples = dataset.get("samples") if isinstance(dataset.get("samples"), list) else []
        methods = dataset.get("methods") if isinstance(dataset.get("methods"), list) else []
        analysis = body.get("analysis")
        created_at = utc_now()

        with get_conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO datasets
                    (name, source_name, sample_count, method_count, payload_json, analysis_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    source_name,
                    len(samples),
                    len(methods),
                    json.dumps(dataset, ensure_ascii=False),
                    json.dumps(analysis, ensure_ascii=False) if analysis is not None else None,
                    created_at,
                ),
            )
            dataset_id = cur.lastrowid

        self.respond(
            {
                "id": dataset_id,
                "name": name,
                "source_name": source_name,
                "sample_count": len(samples),
                "method_count": len(methods),
                "created_at": created_at,
            },
            201,
        )

    def delete_dataset(self, dataset_id: int) -> None:
        if not self.require_admin_token():
            return

        with get_conn() as conn:
            cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        if cur.rowcount == 0:
            self.respond({"error": "Dataset not found"}, 404)
            return
        self.respond({"ok": True})


def main() -> None:
    init_db()
    httpd = ThreadingHTTPServer((HOST, PORT), ApiHandler)
    print(f"ST visual API listening on http://{HOST}:{PORT}", flush=True)
    print(f"SQLite database: {DB_PATH}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
