from __future__ import annotations

import sqlite3
import time
import uuid
import chromadb

from config.settings import Settings
from core.llm_client import GeminiClient

MAX_SNIPPET_CHARS = 4096


class EpisodicStore:
    def __init__(self, settings: Settings, llm: GeminiClient, chroma_client: chromadb.PersistentClient) -> None:
        self.settings = settings
        self.llm = llm
        self.conn = sqlite3.connect(str(settings.sqlite_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self.collection = chroma_client.get_or_create_collection(
            name="episodic_lessons",
            metadata={"hnsw:space": "cosine"},
        )

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS tasks (
                task_id          TEXT PRIMARY KEY,
                user_goal        TEXT NOT NULL,
                status           TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed', 'aborted')),
                total_attempts   INTEGER NOT NULL DEFAULT 0,
                total_tokens     INTEGER NOT NULL DEFAULT 0,
                estimated_cost   REAL NOT NULL DEFAULT 0.0,
                final_output     TEXT,
                created_at_ts    INTEGER NOT NULL,
                completed_at_ts  INTEGER
            );

            CREATE TABLE IF NOT EXISTS attempts (
                attempt_id       TEXT PRIMARY KEY,
                task_id          TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                attempt_num      INTEGER NOT NULL,
                strategy_plan    TEXT NOT NULL,
                action_type      TEXT NOT NULL,
                code_or_args     TEXT,
                exit_code        INTEGER,
                stdout_snippet   TEXT,
                stderr_snippet   TEXT,
                critic_passed    INTEGER NOT NULL CHECK (critic_passed IN (0, 1)),
                critic_score     REAL NOT NULL,
                critic_feedback  TEXT NOT NULL,
                duration_ms      INTEGER NOT NULL,
                created_at_ts    INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS lessons (
                lesson_id        TEXT PRIMARY KEY,
                task_id          TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                attempt_id       TEXT NOT NULL REFERENCES attempts(attempt_id) ON DELETE CASCADE,
                error_category   TEXT NOT NULL,
                root_cause       TEXT NOT NULL,
                lesson_learned   TEXT NOT NULL,
                fix_verified     INTEGER NOT NULL DEFAULT 0 CHECK (fix_verified IN (0, 1)),
                times_reused     INTEGER NOT NULL DEFAULT 0,
                last_reused_ts   INTEGER,
                created_at_ts    INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_tasks (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                title            TEXT NOT NULL,
                due_at           TEXT DEFAULT '',
                status           TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done')),
                created_at_ts    INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_attempts_task ON attempts(task_id);
            CREATE INDEX IF NOT EXISTS idx_lessons_category ON lessons(error_category);
            """
        )
        self.conn.commit()

    def start_task(self, user_goal: str) -> str:
        task_id = f"task_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            "INSERT INTO tasks (task_id, user_goal, status, created_at_ts) VALUES (?, ?, 'running', ?)",
            (task_id, user_goal, int(time.time())),
        )
        self.conn.commit()
        return task_id

    def complete_task(
        self,
        *,
        task_id: str,
        status: str,
        total_attempts: int,
        total_tokens: int,
        estimated_cost: float,
        final_output: str,
    ) -> None:
        self.conn.execute(
            """
            UPDATE tasks
            SET status = ?, total_attempts = ?, total_tokens = ?,
                estimated_cost = ?, final_output = ?, completed_at_ts = ?
            WHERE task_id = ?
            """,
            (status, total_attempts, total_tokens, estimated_cost, final_output[:MAX_SNIPPET_CHARS], int(time.time()), task_id),
        )
        self.conn.commit()

    def log_attempt(
        self,
        *,
        task_id: str,
        attempt_num: int,
        strategy_plan: str,
        action_type: str,
        code_or_args: str,
        exit_code: int,
        stdout: str,
        stderr: str,
        critic_passed: bool,
        critic_score: float,
        critic_feedback: str,
        duration_ms: int,
    ) -> str:
        attempt_id = f"att_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            """
            INSERT INTO attempts (
                attempt_id, task_id, attempt_num, strategy_plan, action_type,
                code_or_args, exit_code, stdout_snippet, stderr_snippet,
                critic_passed, critic_score, critic_feedback, duration_ms, created_at_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt_id,
                task_id,
                attempt_num,
                strategy_plan[:MAX_SNIPPET_CHARS],
                action_type,
                code_or_args[:MAX_SNIPPET_CHARS],
                exit_code,
                stdout[:MAX_SNIPPET_CHARS],
                stderr[:MAX_SNIPPET_CHARS],
                1 if critic_passed else 0,
                critic_score,
                critic_feedback[:MAX_SNIPPET_CHARS],
                duration_ms,
                int(time.time()),
            ),
        )
        self.conn.commit()
        return attempt_id

    def save_lesson(
        self,
        *,
        task_id: str,
        attempt_id: str,
        user_goal: str,
        error_category: str,
        root_cause: str,
        lesson_learned: str,
    ) -> str:
        lesson_id = f"les_{uuid.uuid4().hex[:10]}"
        now_ts = int(time.time())
        self.conn.execute(
            """
            INSERT INTO lessons (
                lesson_id, task_id, attempt_id, error_category,
                root_cause, lesson_learned, created_at_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (lesson_id, task_id, attempt_id, error_category, root_cause, lesson_learned, now_ts),
        )
        self.conn.commit()

        doc = f"[ERROR: {error_category}] Context: {user_goal} | Root Cause: {root_cause} | Lesson: {lesson_learned}"
        emb = self.llm.embed_text(doc)
        self.collection.upsert(
            ids=[lesson_id],
            documents=[doc],
            embeddings=[emb],
            metadatas=[
                {
                    "task_id": task_id,
                    "error_category": error_category,
                    "fix_verified": False,
                    "times_reused": 0,
                    "created_at_ts": now_ts,
                }
            ],
        )
        return lesson_id

    def mark_task_lessons_verified(self, task_id: str) -> None:
        self.conn.execute("UPDATE lessons SET fix_verified = 1 WHERE task_id = ?", (task_id,))
        self.conn.commit()
        rows = self.conn.execute("SELECT lesson_id FROM lessons WHERE task_id = ?", (task_id,)).fetchall()
        for row in rows:
            lid = row["lesson_id"]
            existing = self.collection.get(ids=[lid], include=["metadatas"])
            if existing["metadatas"]:
                meta = dict(existing["metadatas"][0])
                meta["fix_verified"] = True
                self.collection.update(ids=[lid], metadatas=[meta])

    def retrieve_lessons(self, query: str, top_k: int = 4, query_embedding: list[float] | None = None) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []
        emb = query_embedding if query_embedding is not None else self.llm.embed_text(query)
        raw = self.collection.query(
            query_embeddings=[emb],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        lessons: list[dict] = []
        for lid, doc, meta, dist in zip(
            raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
        ):
            lessons.append(
                {
                    "lesson_id": lid,
                    "text": doc,
                    "error_category": meta.get("error_category", ""),
                    "fix_verified": bool(meta.get("fix_verified", False)),
                    "similarity": round(1.0 - float(dist), 3),
                }
            )
        return lessons
