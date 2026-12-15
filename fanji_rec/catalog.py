"""Loader, franchise/eligibility index, and title search for EmbeddingGemma 256D anime snapshots."""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .constants import CREATOR_KEYS, DEFAULT_PUBLIC_MANIFEST_URL, DEFAULT_USER_AGENT, DIMENSION, GENERIC_TAGS

YEAR_RE = re.compile(r"^\d{4}$")


def is_content_tag(tag: str) -> bool:
    if not tag or YEAR_RE.match(tag):
        return False
    if tag in GENERIC_TAGS:
        return False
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
    idx: int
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
    staff: Tuple[Tuple[str, str], ...] = ()
    graph_version: str = ""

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

        self.series_to_indices: Dict[str, List[int]] = {}
        self.idx_to_series: List[str] = []
        for i, s in enumerate(subjects):
            sk = s.canonical_series_key
            self.idx_to_series.append(sk)
            self.series_to_indices.setdefault(sk, []).append(i)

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
                if s.relation_known and (not s.is_mainline or s.relation_type == "ambiguous" or len(s.predecessor_ids) > 0):
                    continue
                self.entry_idx_for_item[i] = i
                self.is_valid_entry[i] = True

        self.valid_entry_indices = np.flatnonzero(self.is_valid_entry).tolist()
        for e_idx in self.valid_entry_indices:
            self.series_to_entry_idx[self.idx_to_series[e_idx]] = e_idx

        self.scores = np.array([s.score for s in subjects], dtype=np.float32)
        self.rating_totals = np.array([s.rating_total for s in subjects], dtype=np.int32)
        self.bayes_qualities = np.array([s.bayes_quality for s in subjects], dtype=np.float32)
        self.log_pop = np.log1p(np.maximum(0, self.rating_totals)).astype(np.float32)
        self.dates = [s.date for s in subjects]
        self.fingerprints = [s.fingerprint for s in subjects]
        self.studios = [s.studio for s in subjects]
        self.content_tag_sets: List[Set[str]] = [set(s.content_tags) for s in subjects]
        self.all_tag_sets: List[Set[str]] = [set(s.tags) for s in subjects]

        # Precomputed lowercase title index for fast Web Lab anime search
        self._search_titles: List[Tuple[int, str, str, int]] = []
        for i, s in enumerate(subjects):
            if not s.nsfw:
                self._search_titles.append((i, s.name_cn.lower(), s.name.lower(), s.rating_total))
        self._search_titles.sort(key=lambda x: -x[3])

    @property
    def vector_version(self) -> int:
        return int(self.manifest.get("vectorVersion") or self.manifest.get("baseVersion") or 0)

    @property
    def base_sha256(self) -> str:
        return str(self.manifest.get("base", {}).get("sha256") or "")

    @property
    def embedding_version(self) -> str:
        return str(self.manifest.get("embeddingVersion") or "")

    @property
    def model_sha256(self) -> str:
        return str(self.manifest.get("modelSha256") or "")

    @classmethod
    def download_public_snapshot(
        cls,
        dest_dir: Path,
        manifest_url: str = DEFAULT_PUBLIC_MANIFEST_URL,
        timeout: float = 30.0,
    ) -> Path:
        """Download and SHA-256 verify the latest public EmbeddingGemma 256D snapshot."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(manifest_url, headers={"User-Agent": DEFAULT_USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            manifest_bytes = resp.read()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        base_ver = str(manifest["baseVersion"])
        expected_sha = str(manifest["base"]["sha256"])
        base_rel_url = str(manifest["base"]["url"])
        base_url = urllib.parse.urljoin(manifest_url, base_rel_url)

        base_path = dest_dir / "anime" / "base" / base_ver
        base_path.parent.mkdir(parents=True, exist_ok=True)
        need_download = True
        if base_path.exists():
            if hashlib.sha256(base_path.read_bytes()).hexdigest() == expected_sha:
                need_download = False

        if need_download:
            tmp = base_path.with_suffix(".tmp")
            breq = urllib.request.Request(base_url, headers={"User-Agent": DEFAULT_USER_AGENT})
            h = hashlib.sha256()
            with urllib.request.urlopen(breq, timeout=180.0) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                    out.write(chunk)
            if h.hexdigest() != expected_sha:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"Downloaded base snapshot SHA mismatch: {h.hexdigest()} != {expected_sha}")
            tmp.replace(base_path)

        m_tmp = dest_dir / "manifest.tmp"
        m_tmp.write_bytes(manifest_bytes)
        m_tmp.replace(dest_dir / "manifest")
        return dest_dir

    @classmethod
    def load(cls, snapshot_dir: Path) -> "Catalog":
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
            if type(r.get("nsfw")) is not bool:
                raise ValueError(f"Missing or invalid nsfw flag for subject {sid}")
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
                nsfw=r["nsfw"],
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
                graph_version=str(r.get("graphVersion") or ""),
                staff=tuple((key, staff[key]) for key in ("动画制作", "制作公司", "制作", "製作", "导演", "監督", "原作")
                            if isinstance(staff.get(key), str) and staff[key]),
            ))

        return cls(manifest, pack_info, subjects, vectors)

    def search_subjects(self, query: str, limit: int = 12) -> List[SubjectMeta]:
        """Fast substring + numeric ID search over non-NSFW catalog anime."""
        q = (query or "").strip()
        if not q:
            return [self.subjects[i] for i, _, _, _ in self._search_titles[:limit]]
        if q.isdigit():
            sid = int(q)
            idx = self.id_to_idx.get(sid)
            if idx is not None and not self.subjects[idx].nsfw:
                return [self.subjects[idx]]
        ql = q.lower()
        exact: List[SubjectMeta] = []
        prefix: List[SubjectMeta] = []
        substr: List[SubjectMeta] = []
        for i, cn, orig, _ in self._search_titles:
            if cn == ql or orig == ql:
                exact.append(self.subjects[i])
            elif cn.startswith(ql) or orig.startswith(ql):
                prefix.append(self.subjects[i])
            elif ql in cn or ql in orig:
                substr.append(self.subjects[i])
            if len(exact) + len(prefix) + len(substr) >= limit * 4 and len(exact) + len(prefix) >= limit:
                break
        return (exact + prefix + substr)[:limit]

    def entered_series_keys(self, history_items: List[Tuple[int, int, float]]) -> Set[str]:
        entered = set()
        for idx, status, _ in history_items:
            if 0 <= idx < self.n_items and status in (2, 3, 4, 5):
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
        """Apply Fanji production candidate rules (non-NSFW, exclude entered series, collapse to mainline entry)."""
        entered = self.entered_series_keys(history_items)
        seen_ids = set()
        for idx, status, _ in history_items:
            if 0 <= idx < self.n_items and (status in (2, 3, 4, 5) or (exclude_wish and status == 1)):
                seen_ids.add(idx)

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
