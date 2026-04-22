"""
SQLite-backed mini-platform that mirrors the 6 core OASIS tables:

  users     (id, name, role, bio, followers_count)
  posts     (id, user_id, content, image_path, likes, dislikes, created_at)
  comments  (id, post_id, user_id, content, likes, created_at,
              reply_to_comment_id)
  follows   (follower, followed)
  likes     (user_id, post_id, kind)   -- kind in {"like", "dislike"}
  traces    (id, ts, user_id, action, target_kind, target_id, payload)

All inserts go through the same `Channel`-style API as OASIS so higher-level
orchestration code can be written platform-agnostic.
"""
import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple


SCHEMA = [
    """CREATE TABLE IF NOT EXISTS users(
       id INTEGER PRIMARY KEY,
       name TEXT, role TEXT, bio TEXT,
       followers_count INTEGER DEFAULT 0,
       hourly_vec TEXT                      -- JSON list[24]
    )""",
    """CREATE TABLE IF NOT EXISTS posts(
       id INTEGER PRIMARY KEY AUTOINCREMENT,
       user_id INTEGER,
       content TEXT,
       image_path TEXT,
       likes INTEGER DEFAULT 0,
       dislikes INTEGER DEFAULT 0,
       reposts INTEGER DEFAULT 0,
       created_at REAL
    )""",
    """CREATE TABLE IF NOT EXISTS comments(
       id INTEGER PRIMARY KEY AUTOINCREMENT,
       post_id INTEGER,
       user_id INTEGER,
       content TEXT,
       likes INTEGER DEFAULT 0,
       reply_to INTEGER,
       created_at REAL
    )""",
    """CREATE TABLE IF NOT EXISTS follows(
       follower INTEGER, followed INTEGER,
       PRIMARY KEY(follower, followed)
    )""",
    """CREATE TABLE IF NOT EXISTS likes(
       user_id INTEGER, post_id INTEGER, kind TEXT,
       PRIMARY KEY(user_id, post_id, kind)
    )""",
    """CREATE TABLE IF NOT EXISTS traces(
       id INTEGER PRIMARY KEY AUTOINCREMENT,
       ts REAL, user_id INTEGER,
       action TEXT, target_kind TEXT, target_id INTEGER,
       payload TEXT
    )""",
]


class MiniPlatform:
    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        if db_path != ":memory:" and os.path.exists(db_path):
            os.remove(db_path)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        for s in SCHEMA:
            self._conn.execute(s)
        self._conn.commit()

    # ------------------------------------------------------------------
    def close(self):
        self._conn.commit()
        self._conn.close()

    def _exec(self, sql: str, args=()):
        cur = self._conn.execute(sql, args)
        self._conn.commit()
        return cur

    # ------------------------------------------------------------------
    # registration
    # ------------------------------------------------------------------
    def register_user(self, user_id: int, name: str, role: str, bio: str,
                       followers_count: int = 0, hourly_vec=None) -> None:
        self._exec(
            "INSERT OR REPLACE INTO users VALUES(?,?,?,?,?,?)",
            (user_id, name, role, bio, followers_count,
             json.dumps(hourly_vec or [0.5] * 24)),
        )

    def follow(self, follower: int, followed: int):
        if follower == followed:
            return
        self._exec("INSERT OR IGNORE INTO follows VALUES(?,?)", (follower, followed))
        self._exec("UPDATE users SET followers_count = followers_count + 1 "
                   "WHERE id=?", (followed,))

    # ------------------------------------------------------------------
    # posting / comment / like  (each also writes to traces)
    # ------------------------------------------------------------------
    def _trace(self, user_id: int, action: str,
               target_kind: Optional[str] = None,
               target_id: Optional[int] = None,
               payload: Optional[dict] = None):
        self._exec(
            "INSERT INTO traces(ts,user_id,action,target_kind,target_id,payload) "
            "VALUES(?,?,?,?,?,?)",
            (time.time(), user_id, action, target_kind, target_id,
             json.dumps(payload or {}, ensure_ascii=False)),
        )

    def create_post(self, user_id: int, content: str,
                     image_path: Optional[str] = None) -> int:
        cur = self._exec(
            "INSERT INTO posts(user_id,content,image_path,created_at) "
            "VALUES(?,?,?,?)",
            (user_id, content, image_path, time.time()),
        )
        pid = cur.lastrowid
        self._trace(user_id, "create_post", "post", pid, {"content": content[:120]})
        return pid

    def create_comment(self, user_id: int, post_id: int, content: str,
                        reply_to: Optional[int] = None) -> int:
        cur = self._exec(
            "INSERT INTO comments(post_id,user_id,content,reply_to,created_at) "
            "VALUES(?,?,?,?,?)",
            (post_id, user_id, content, reply_to, time.time()),
        )
        cid = cur.lastrowid
        self._trace(user_id, "create_comment", "post", post_id,
                    {"comment_id": cid, "content": content[:120]})
        return cid

    def like(self, user_id: int, post_id: int, kind: str = "like"):
        assert kind in ("like", "dislike")
        try:
            self._exec("INSERT INTO likes VALUES(?,?,?)", (user_id, post_id, kind))
        except sqlite3.IntegrityError:
            return  # already voted
        col = "likes" if kind == "like" else "dislikes"
        self._exec(f"UPDATE posts SET {col}={col}+1 WHERE id=?", (post_id,))
        self._trace(user_id, kind, "post", post_id, {})

    def repost(self, user_id: int, post_id: int,
               note: Optional[str] = None) -> int:
        row = self._conn.execute(
            "SELECT content,image_path FROM posts WHERE id=?", (post_id,)
        ).fetchone()
        if row is None:
            return -1
        content = (note + "\n\n") if note else ""
        content += f"[RT post#{post_id}] " + (row["content"] or "")
        new_id = self.create_post(user_id, content, row["image_path"])
        self._exec("UPDATE posts SET reposts=reposts+1 WHERE id=?", (post_id,))
        self._trace(user_id, "repost", "post", post_id, {"new_post_id": new_id})
        return new_id

    # ------------------------------------------------------------------
    # read helpers
    # ------------------------------------------------------------------
    def get_post(self, post_id: int) -> Optional[dict]:
        r = self._conn.execute("SELECT * FROM posts WHERE id=?", (post_id,)).fetchone()
        return dict(r) if r else None

    def get_all_posts(self) -> List[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT p.*, u.followers_count AS author_followers, u.name AS author_name "
            "FROM posts p LEFT JOIN users u ON p.user_id=u.id"
        )]

    def get_comments(self, post_id: int) -> List[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT c.*, u.name AS author_name, u.role AS author_role "
            "FROM comments c LEFT JOIN users u ON c.user_id=u.id "
            "WHERE c.post_id=? ORDER BY c.created_at", (post_id,))]

    def get_user(self, user_id: int) -> Optional[dict]:
        r = self._conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        return dict(r) if r else None

    def get_followers(self, user_id: int) -> List[int]:
        return [r["follower"] for r in self._conn.execute(
            "SELECT follower FROM follows WHERE followed=?", (user_id,))]

    def get_timeline(self, post_id: int) -> dict:
        """Return (post, comments, actions) as a self-contained tree for δ-labeling."""
        post = self.get_post(post_id)
        if post is None:
            return {}
        post["comments"] = self.get_comments(post_id)
        post["likes"] = post.get("likes", 0)
        post["dislikes"] = post.get("dislikes", 0)
        post["reposts"] = post.get("reposts", 0)
        actions = [dict(r) for r in self._conn.execute(
            "SELECT t.*, u.name AS actor_name, u.role AS actor_role "
            "FROM traces t LEFT JOIN users u ON t.user_id=u.id "
            "WHERE (target_kind='post' AND target_id=?) "
            "   OR action='create_post' "
            "ORDER BY ts", (post_id,))]
        # Parse JSON payload for convenience
        for a in actions:
            try:
                a["payload"] = json.loads(a.get("payload") or "{}")
            except Exception:
                pass
        return {"post": post, "actions": actions}
