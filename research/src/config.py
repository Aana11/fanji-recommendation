"""Central configuration for Recommendation Core 3.0 local research."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_DIR = REPO_ROOT / "research" / "recommendation-core-v3"
RESULTS_DIR = RESEARCH_DIR / "results"

# Ignored by root .gitignore (/_*) so large data/weights/venv never enter git.
WORK_DIR = REPO_ROOT / "_rec_v3_work"
RAW_DIR = WORK_DIR / "raw"
SNAPSHOT_DIR = RAW_DIR / "snapshot"
BANGUMI15M_ZIP = RAW_DIR / "bangumi15m.zip"
BANGUMI15M_DIR = RAW_DIR / "bangumi15m"
DATASET_DIR = WORK_DIR / "dataset"
MODELS_DIR = WORK_DIR / "models"

SEED = 42

# Bangumi collection status codes (standard Bangumi API / Fanji CollectionType):
# 1=WISH, 2=COLLECT, 3=DOING, 4=ON_HOLD, 5=DROPPED
STATUS_WISH = 1
STATUS_COLLECT = 2
STATUS_DOING = 3
STATUS_ON_HOLD = 4
STATUS_DROPPED = 5

# Generic non-genre tags filtered out by Fanji MultiTasteProfileBuilder & cross-genre analysis
GENERIC_TAGS = frozenset({
    "动画", "日本", "日本动画", "TV", "OVA", "OAD", "WEB", "剧场版", "电影",
    "动漫", "番剧", "原创", "漫改", "轻改", "漫画改", "轻小说改", "游戏改",
    "小说改", "国产", "中国", "欧美", "美国", "短片", "泡面番", "里番",
    "续作", "完结", "新番", "老番", "经典", "补番",
})
