"""Anonymous card assessments and independent blind-test counts."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from ..pack import SUPPORTED_ALGORITHMS
from ..user_similarity import USER_SIM_MODES

CARD_ACTIONS = ("detail", "wish", "doing", "collect", "dropped", "clear")
CARD_VOTES = ("very_accurate", "interested", "neutral", "not_interested")
SIMILARITY_VOTES = ("very_accurate", "accurate", "overestimated", "underestimated", "inaccurate")
SOURCES = ("client", "web")
CARD_ALGORITHMS = (*SUPPORTED_ALGORITHMS, "similar_hybrid", "similar_cf", "similar_semantic")
TOKEN_MAX_AGE_SECONDS = 7 * 86400


class FeedbackStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS card_feedback_v2 (
                    assessment_id TEXT PRIMARY KEY NOT NULL,
                    model_version TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    subject_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    vote TEXT NOT NULL,
                    generated_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS card_feedback_v2_research
                    ON card_feedback_v2(updated_at, model_version, algorithm, source);
                CREATE TABLE IF NOT EXISTS discovery_visible_v1 (
                    assessment_id TEXT PRIMARY KEY, model TEXT, subject_id INTEGER,
                    policy TEXT, position INTEGER, recall TEXT, kind TEXT, probability REAL,
                    fusion REAL, content REAL, long_tail INTEGER, recent INTEGER, shown_day INTEGER
                );
                CREATE TABLE IF NOT EXISTS discovery_outcomes (
                    assessment_id TEXT PRIMARY KEY,
                    display_position INTEGER, eligible INTEGER NOT NULL DEFAULT 0,
                    detail INTEGER NOT NULL DEFAULT 0, state TEXT
                );
                CREATE INDEX IF NOT EXISTS discovery_week ON discovery_visible_v1(shown_day);
                CREATE TABLE IF NOT EXISTS blind_votes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    algo_a TEXT NOT NULL,
                    algo_b TEXT NOT NULL,
                    winner TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS similarity_feedback_v1 (
                    assessment_id TEXT PRIMARY KEY NOT NULL,
                    model_version TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    pair_input_mode TEXT NOT NULL,
                    score_bucket TEXT NOT NULL,
                    source TEXT NOT NULL,
                    vote TEXT NOT NULL,
                    generated_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS similarity_feedback_v1_research
                    ON similarity_feedback_v1(updated_at, model_version, mode, source);
                CREATE TABLE IF NOT EXISTS feedback_metadata (
                    name TEXT PRIMARY KEY NOT NULL,
                    value BLOB NOT NULL
                );
            """)
            db.execute("INSERT OR IGNORE INTO feedback_metadata VALUES ('card_signing_key', ?)", (secrets.token_bytes(32),))
            self._key = db.execute("SELECT value FROM feedback_metadata WHERE name='card_signing_key'").fetchone()[0]

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def issue(self, model_version: str, algorithm: str, subject_id: int, source: str, context=None) -> str:
        claim = [secrets.token_hex(16), model_version, algorithm, subject_id, source, int(time.time())]
        if context is not None:
            claim.insert(-1, context)
        encoded = base64.urlsafe_b64encode(json.dumps(claim, separators=(",", ":")).encode("utf-8")).rstrip(b"=")
        signature = hmac.digest(self._key, encoded, "sha256").hex()
        return f"{encoded.decode('ascii')}.{signature}"

    def verify(self, token: object) -> tuple | None:
        if not isinstance(token, str) or not token.isascii() or len(token) > 512 or token.count(".") != 1:
            return None
        body, signature = token.split(".")
        if not hmac.compare_digest(signature, hmac.digest(self._key, body.encode("ascii"), "sha256").hex()):
            return None
        claim = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if not 0 <= int(time.time()) - claim[-1] <= TOKEN_MAX_AGE_SECONDS:
            return None
        return tuple(claim)

    @staticmethod
    def _visible(db, claim, now):
        assessment, model, _, subject, _, context, _ = claim
        db.execute("INSERT OR IGNORE INTO discovery_visible_v1 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (assessment, model, subject, *context, now // 86400))

    def visible(self, tokens, positions=None, eligible=False):
        claims = [self.verify(t) for t in tokens]
        with closing(self._connect()) as db, db:
            count = 0
            for index, claim in enumerate(claims):
                if not claim or len(claim) != 7:
                    continue
                self._visible(db, claim, int(time.time()))
                db.execute("""
                    INSERT INTO discovery_outcomes(assessment_id, display_position, eligible)
                    VALUES (?, ?, ?) ON CONFLICT(assessment_id) DO UPDATE SET
                    eligible=max(eligible, excluded.eligible),
                    display_position=coalesce(display_position, excluded.display_position)
                """, (claim[0], positions[index] if positions else None, int(eligible)))
                count += 1
        return count

    def action(self, token, action):
        claim = self.verify(token)
        if not claim or len(claim) != 7 or claim[4] != "client" or action not in CARD_ACTIONS:
            return False
        with closing(self._connect()) as db, db:
            if action == "detail":
                row = db.execute("UPDATE discovery_outcomes SET detail=1 WHERE assessment_id=? AND eligible=1",
                                 (claim[0],))
            else:
                row = db.execute("UPDATE discovery_outcomes SET state=? WHERE assessment_id=? AND eligible=1",
                                 (None if action == "clear" else action, claim[0]))
            return row.rowcount == 1

    def record_card_vote(self, claim: tuple, vote: str) -> str:
        assessment, model, algo, subject, source, *_, generated = claim
        now = int(time.time())
        with closing(self._connect()) as db, db:
            if len(claim) == 7:
                self._visible(db, claim, now)
            db.execute("""
                INSERT INTO card_feedback_v2 VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(assessment_id) DO UPDATE SET vote=excluded.vote, updated_at=excluded.updated_at
                WHERE card_feedback_v2.vote <> excluded.vote
            """, (assessment, model, algo, subject, source, vote, generated, now, now))
        return vote

    def card_status(self, tokens: list) -> dict[str, str]:
        assessments: dict[str, list[int]] = {}
        for index, token in enumerate(tokens):
            claim = self.verify(token)
            if claim is not None:
                assessments.setdefault(claim[0], []).append(index)
        if not assessments:
            return {}
        placeholders = ",".join("?" for _ in assessments)
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT assessment_id, vote FROM card_feedback_v2 WHERE assessment_id IN ({placeholders})",
                tuple(assessments),
            )
            return {str(index): vote for assessment, vote in rows for index in assessments[assessment]}

    def record_blind_vote(self, model_version: str, algo_a: str, algo_b: str, winner: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO blind_votes(model_version, algo_a, algo_b, winner, created_at) VALUES(?,?,?,?,?)",
                (model_version, algo_a, algo_b, winner, int(time.time())),
            )

    def issue_similarity(
        self,
        model_version: str,
        mode: str,
        pair_input_mode: str,
        score_100: float,
        source: str,
    ) -> str:
        bucket = (
            "85_100" if score_100 >= 85 else
            "68_84" if score_100 >= 68 else
            "45_67" if score_100 >= 45 else
            "22_44" if score_100 >= 22 else "0_21"
        )
        claim = ["sim1", secrets.token_hex(16), model_version, mode, pair_input_mode, bucket, source, int(time.time())]
        encoded = base64.urlsafe_b64encode(json.dumps(claim, separators=(",", ":")).encode("utf-8")).rstrip(b"=")
        signature = hmac.digest(self._key, encoded, "sha256").hex()
        return f"{encoded.decode('ascii')}.{signature}"

    def verify_similarity(self, token: object) -> tuple | None:
        claim = self.verify(token)
        if claim is None or len(claim) != 8 or claim[0] != "sim1":
            return None
        if claim[3] not in USER_SIM_MODES or claim[6] not in SOURCES:
            return None
        return claim

    def record_similarity_vote(self, claim: tuple, vote: str) -> str:
        _, assessment, model, mode, pair_mode, bucket, source, generated = claim
        now = int(time.time())
        with closing(self._connect()) as db, db:
            db.execute("""
                INSERT INTO similarity_feedback_v1 VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(assessment_id) DO UPDATE SET vote=excluded.vote, updated_at=excluded.updated_at
                WHERE similarity_feedback_v1.vote <> excluded.vote
            """, (assessment, model, mode, pair_mode, bucket, source, vote, generated, now, now))
        return vote

    def stats(self) -> dict:
        with closing(self._connect()) as db:
            card_rows = db.execute("""
                SELECT model_version, algorithm, source, vote, COUNT(*)
                FROM card_feedback_v2 GROUP BY model_version, algorithm, source, vote
                ORDER BY model_version, algorithm, source, vote
            """).fetchall()
            blind_rows = db.execute("""
                SELECT algo_a, algo_b, winner, COUNT(*) FROM blind_votes GROUP BY algo_a, algo_b, winner
            """).fetchall()
            sim_rows = db.execute("""
                SELECT model_version, mode, pair_input_mode, source, vote, COUNT(*)
                FROM similarity_feedback_v1 GROUP BY model_version, mode, pair_input_mode, source, vote
                ORDER BY model_version, mode, pair_input_mode, source, vote
            """).fetchall()

        card = {scope: {a: dict.fromkeys(CARD_VOTES, 0) for a in CARD_ALGORITHMS}
                for scope in ("all", *SOURCES)}
        for _, algo, source, vote, count in card_rows:
            card["all"][algo][vote] += count
            card[source][algo][vote] += count

        blind = {a: {"wins": 0, "losses": 0, "ties": 0} for a in SUPPORTED_ALGORITHMS}
        for a, b, winner, count in blind_rows:
            if winner == "tie":
                blind[a]["ties"] += count
                blind[b]["ties"] += count
            else:
                win, lose = (a, b) if winner == "a" else (b, a)
                blind[win]["wins"] += count
                blind[lose]["losses"] += count

        sim_by_source = {scope: {m: dict.fromkeys(SIMILARITY_VOTES, 0) for m in USER_SIM_MODES}
                         for scope in ("all", *SOURCES)}
        sim_by_pair_mode: dict[str, dict[str, int]] = {}
        for _, mode, pair_mode, source, vote, count in sim_rows:
            if mode in sim_by_source["all"] and vote in SIMILARITY_VOTES:
                sim_by_source["all"][mode][vote] += count
                if source in sim_by_source:
                    sim_by_source[source][mode][vote] += count
            bucket = sim_by_pair_mode.setdefault(pair_mode, dict.fromkeys(SIMILARITY_VOTES, 0))
            if vote in bucket:
                bucket[vote] += count

        return {
            "cardBySource": card,
            "cardByModel": [
                {"modelVersion": model, "algorithm": algo, "source": source, "vote": vote, "count": count}
                for model, algo, source, vote, count in card_rows
            ],
            "blindByAlgorithm": blind,
            "similarityBySource": sim_by_source,
            "similarityByPairMode": sim_by_pair_mode,
            "similarityByModel": [
                {"modelVersion": model, "mode": mode, "pairInputMode": pair_mode, "source": source, "vote": vote, "count": count}
                for model, mode, pair_mode, source, vote, count in sim_rows
            ],
            "totalCardVotes": sum(row[-1] for row in card_rows),
            "totalBlindVotes": sum(row[-1] for row in blind_rows),
            "totalSimilarityVotes": sum(row[-1] for row in sim_rows),
        }
