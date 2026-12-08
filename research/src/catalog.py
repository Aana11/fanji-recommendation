"""Loader and franchise/eligibility index for Fanji's frozen EmbeddingGemma 256D snapshot."""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import GENERIC_TAGS, SNAPSHOT_DIR

DIMENSION = 256
CREATOR_KEYS = ("原作", "导演", "監督", "动画制作", "制作公司")
YEAR_RE = re.compile(r"^\d{4}$")


def is_content_tag(tag: str) -> bool:
    if not tag or YEAR_RE.match(tag):
        return False
    if tag in GENERIC_TAGS:
        return False
    # Filter year-month tags like 2020年4月 or 2019年
    if re.match(r"^\d{4}年", tag):
        return False
    return True


def normalize_platform(raw: str) -> str:
    s = (raw or "").strip().upper()
    if s in ("1", "TV"):
        return "TV"
    if s in ("2", "OVA", "OAD"):
        return "OVA"
    if s in ("3", "MOVIE", "剧场版"):
        return "MOVIE"
    if s in ("5", "WEB"):
        return "WEB"
    return "OTHER"


@dataclass
class SubjectMeta:
    subject_id: int
    idx: int  # 0..N-1 index in catalog arrays
    name: str
    name_cn: str
    score: float
    rating_total: int
    rank: int
    nsfw: bool
    date: str
    platform: str
    episodes: str
    tags: Tuple[str, ...]
    content_tags: Tuple[str, ...]
    meta_tags: Tuple[str, ...]
    creators: Tuple[str, ...]
    studio: str
    relation_known: bool
    relation_type: str
    series_key: str
    ip_key: str
    is_mainline: bool
    entry_subject_id: int
    predecessor_ids: Tuple[int, ...]
    related_ids: Tuple[int, ...]
    series_member_ids: Tuple[int, ...]
    bayes_quality: float

    @property
    def display_title(self) -> str:
        return self.name_cn or self.name or f"Subject #{self.subject_id}"

    @property
    def canonical_series_key(self) -> str:
        if self.relation_known and self.series_key:
            return self.series_key
        return f"subject:{self.subject_id}"

    @property
    def fingerprint(self) -> str:
        base = (self.name or self.name_cn).strip().lower()
        return f"{base}|{self.date}|{self.platform}"


class Catalog:
    """Verified, immutable view of Fanji's EmbeddingGemma 256D anime snapshot."""

    def __init__(self, manifest: dict, pack_info: dict, subjects: List[SubjectMeta], vectors: np.ndarray):
        self.manifest = manifest
        self.pack_info = pack_info
        self.subjects = subjects
        self.vectors = vectors  # shape (N, 256), float32, L2-normalized
        self.n_items = len(subjects)
        self.id_to_idx: Dict[int, int] = {s.subject_id: i for i, s in enumerate(subjects)}
        self.idx_to_id: np.ndarray = np.array([s.subject_id for s in subjects], dtype=np.int64)

        # Series mappings
        self.series_to_indices: Dict[str, List[int]] = {}
        self.idx_to_series: List[str] = []
        for i, s in enumerate(subjects):
            sk = s.canonical_series_key
            self.idx_to_series.append(sk)
            self.series_to_indices.setdefault(sk, []).append(i)

        # Map each subject idx -> valid display entry idx (or -1 if ineligible under production rules)
        # Matches FranchiseCollapse.ets + CoreV2Policy.ets defaults:
        # hideNsfw=True, entryOnly=True, onePerSeries=True, hideSideStories=False
        self.non_nsfw_mask = np.array([not s.nsfw for s in subjects], dtype=bool)
        self.entry_idx_for_item = np.full(self.n_items, -1, dtype=np.int32)
        self.is_valid_entry = np.zeros(self.n_items, dtype=bool)
        self.valid_entry_indices: List[int] = []
        self.series_to_entry_idx: Dict[str, int] = {}

        for i, s in enumerate(subjects):
            if s.nsfw:
                continue
            if s.relation_known and s.series_key:
                if not s.is_mainline or s.relation_type == "ambiguous":
                    continue
                e_idx = self.id_to_idx.get(s.entry_subject_id, -1)
                if e_idx < 0:
                    continue
                es = subjects[e_idx]
                if es.nsfw or not es.is_mainline or len(es.predecessor_ids) > 0:
                    continue
                if es.canonical_series_key != s.canonical_series_key:
                    continue
                self.entry_idx_for_item[i] = e_idx
                if i == e_idx:
                    self.is_valid_entry[i] = True
            else:
                # Standalone anime (no multi-entry seriesKey): it is its own entry!
                if s.relation_known and (not s.is_mainline or s.relation_type == "ambiguous" or len(s.predecessor_ids) > 0):
                    continue
                self.entry_idx_for_item[i] = i
                self.is_valid_entry[i] = True

        self.valid_entry_indices = np.flatnonzero(self.is_valid_entry).tolist()
        for e_idx in self.valid_entry_indices:
            self.series_to_entry_idx[self.idx_to_series[e_idx]] = e_idx

        # Precompute scalar arrays for fast vectorized ranking
        self.scores = np.array([s.score for s in subjects], dtype=np.float32)
        self.rating_totals = np.array([s.rating_total for s in subjects], dtype=np.int32)
        self.bayes_qualities = np.array([s.bayes_quality for s in subjects], dtype=np.float32)
        self.log_pop = np.log1p(np.maximum(0, self.rating_totals)).astype(np.float32)
        self.dates = [s.date for s in subjects]
        self.fingerprints = [s.fingerprint for s in subjects]
        self.studios = [s.studio for s in subjects]

        # Precompute content tag sets for fast cross-genre and diversity metrics
        self.content_tag_sets: List[Set[str]] = [set(s.content_tags) for s in subjects]
        self.all_tag_sets: List[Set[str]] = [set(s.tags) for s in subjects]

    @classmethod
    def load(cls, snapshot_dir: Path = SNAPSHOT_DIR) -> "Catalog":
        manifest = json.loads((snapshot_dir / "manifest").read_text(encoding="utf-8"))
        base_ver = str(manifest["baseVersion"])
        archive_path = snapshot_dir / "anime" / "base" / base_ver
        actual_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        if actual_sha != manifest["base"]["sha256"]:
            raise ValueError(f"Snapshot SHA mismatch: {actual_sha} != {manifest['base']['sha256']}")

        with tarfile.open(archive_path, "r:gz") as tf:
            pack_info = json.loads(tf.extractfile("pack.json").read().decode("utf-8"))
            vec_bytes = tf.extractfile("vectors.bin").read()
            if hashlib.sha256(vec_bytes).hexdigest() != pack_info["vectorsSha256"]:
                raise ValueError("vectors.bin SHA mismatch")
            subj_bytes = tf.extractfile("subjects.jsonl").read()
            if hashlib.sha256(subj_bytes).hexdigest() != pack_info["subjectsSha256"]:
                raise ValueError("subjects.jsonl SHA mismatch")

        dtype = np.dtype([("id", "<u4"), ("vector", "<f4", (DIMENSION,))])
        packed = np.frombuffer(vec_bytes, dtype=dtype)
        vectors = np.ascontiguousarray(packed["vector"], dtype=np.float32)
        packed_ids = packed["id"].astype(np.int64)

        subjects: List[SubjectMeta] = []
        for idx, line in enumerate(subj_bytes.decode("utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            sid = int(r["subjectId"])
            if sid != int(packed_ids[idx]):
                raise ValueError(f"ID order mismatch at {idx}: {sid} != {packed_ids[idx]}")
            staff = r.get("staff") or {}
            creators_list = []
            seen_c = set()
            for k in CREATOR_KEYS:
                v = (staff.get(k) or "").strip()
                if v and v not in seen_c:
                    seen_c.add(v)
                    creators_list.append(v)
            tags = tuple(r.get("tags") or ())
            content_tags = tuple(t for t in tags if is_content_tag(t))
            rating_total = max(0, int(r.get("ratingTotal") or 0))
            score = float(r.get("score") or 0.0)
            bayes_q = float(np.clip((rating_total * score + 100.0 * 6.5) / (rating_total + 100.0) / 10.0, 0.0, 1.0))

            subjects.append(SubjectMeta(
                subject_id=sid,
                idx=idx,
                name=r.get("name") or "",
                name_cn=r.get("nameCn") or "",
                score=score,
                rating_total=rating_total,
                rank=int(r.get("rank") or 0),
                nsfw=bool(r.get("nsfw", False)),
                date=r.get("date") or "",
                platform=normalize_platform(r.get("platform") or ""),
                episodes=str(r.get("episodes") or ""),
                tags=tags,
                content_tags=content_tags,
                meta_tags=tuple(r.get("metaTags") or ()),
                creators=tuple(creators_list),
                studio=(staff.get("动画制作") or "").strip(),
                relation_known=bool(r.get("relationKnown", False)),
                relation_type=r.get("relationType") or "",
                series_key=r.get("seriesKey") or "",
                ip_key=r.get("ipKey") or "",
                is_mainline=bool(r.get("isMainline", True)),
                entry_subject_id=int(r.get("entrySubjectId") or sid),
                predecessor_ids=tuple(int(x) for x in (r.get("predecessorIds") or ())),
                related_ids=tuple(int(x) for x in (r.get("relatedIds") or ())),
                series_member_ids=tuple(int(x) for x in (r.get("seriesMemberIds") or ())),
                bayes_quality=bayes_q,
            ))

        return cls(manifest, pack_info, subjects, vectors)

    def entered_series_keys(self, history_items: List[Tuple[int, int, float]]) -> Set[str]:
        """Return all series keys entered by user (status in COLLECT, DOING, ON_HOLD, DROPPED)."""
        # history_items: list of (item_idx, status, rating)
        entered = set()
        for idx, status, _ in history_items:
            if status in (2, 3, 4, 5):  # COLLECT, DOING, ON_HOLD, DROPPED
                entered.add(self.idx_to_series[idx])
        return entered

    def collapse_and_filter_scores(
        self,
        raw_scores: np.ndarray,
        history_items: List[Tuple[int, int, float]],
        top_k: int = 20,
        exclude_wish: bool = True,
        allowed_item_mask: Optional[np.ndarray] = None,
    ) -> List[Tuple[int, float]]:
        """Apply Fanji production candidate rules (non-NSFW, exclude entered series, collapse to mainline entry).

        Returns list of (entry_item_idx, best_franchise_score) of length <= top_k, strictly zero duplicate series.
        """
        entered = self.entered_series_keys(history_items)
        seen_ids = set()
        for idx, status, _ in history_items:
            if status in (2, 3, 4, 5) or (exclude_wish and status == 1):
                seen_ids.add(idx)

        # Fast top candidate extraction: take top 2000 raw items to collapse franchises cleanly
        scores = raw_scores.astype(np.float64, copy=True)
        scores[~self.non_nsfw_mask] = -1e18
        if allowed_item_mask is not None:
            scores[~allowed_item_mask] = -1e18
        if seen_ids:
            scores[list(seen_ids)] = -1e18

        k_pool = min(max(top_k * 40, 1000), self.n_items)
        if k_pool < self.n_items:
            top_cand = np.argpartition(scores, -k_pool)[-k_pool:]
            top_cand = top_cand[np.argsort(-scores[top_cand], kind="mergesort")]
        else:
            top_cand = np.argsort(-scores, kind="mergesort")

        chosen: List[Tuple[int, float]] = []
        used_series: Set[str] = set()
        used_entries: Set[int] = set()
        used_fp: Set[str] = set()

        for idx in top_cand:
            idx = int(idx)
            sc = float(scores[idx])
            if sc <= -1e17:
                break
            sk = self.idx_to_series[idx]
            if sk in entered or sk in used_series:
                continue
            e_idx = int(self.entry_idx_for_item[idx])
            if e_idx < 0 or e_idx in seen_ids or e_idx in used_entries:
                continue
            if allowed_item_mask is not None and not allowed_item_mask[e_idx]:
                continue
            e_sk = self.idx_to_series[e_idx]
            if e_sk in entered or e_sk in used_series:
                continue
            fp = self.fingerprints[e_idx]
            if fp in used_fp:
                continue
            used_series.add(sk)
            used_series.add(e_sk)
            used_entries.add(e_idx)
            used_fp.add(fp)
            chosen.append((e_idx, sc))
            if len(chosen) >= top_k:
                break
        return chosen
