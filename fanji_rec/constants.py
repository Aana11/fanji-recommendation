"""Shared domain constants for Fanji Recommendation Core 3.0."""
from __future__ import annotations

DIMENSION = 256
SCHEMA_VERSION = 1
PACK_FORMAT_V1 = "core30-fp16-v1"
PACK_FORMAT_V2 = "core30-fp16-v2"

SEED = 42

# Standard Bangumi collection status codes:
# 1=WISH, 2=COLLECT, 3=DOING, 4=ON_HOLD, 5=DROPPED
STATUS_WISH = 1
STATUS_COLLECT = 2
STATUS_DOING = 3
STATUS_ON_HOLD = 4
STATUS_DROPPED = 5

STATUS_LABELS = {
    STATUS_WISH: "想看",
    STATUS_COLLECT: "看过",
    STATUS_DOING: "在看",
    STATUS_ON_HOLD: "搁置",
    STATUS_DROPPED: "抛弃",
}

DEFAULT_PUBLIC_MANIFEST_URL = "https://snapshot.junmeng.work/recommend/v1/manifest"
DEFAULT_USER_AGENT = "fanji-recommendation/3.0 (https://github.com/Aana11/fanji-recommendation)"

CREATOR_KEYS = ("原作", "导演", "監督", "动画制作", "制作公司")

# Generic non-genre tags filtered out by content tag analysis
GENERIC_TAGS = frozenset({
    "动画", "日本", "日本动画", "TV", "OVA", "OAD", "WEB", "剧场版", "电影",
    "动漫", "番剧", "原创", "漫改", "轻改", "漫画改", "轻小说改", "游戏改",
    "小说改", "国产", "中国", "欧美", "美国", "短片", "泡面番", "里番",
    "续作", "完结", "新番", "老番", "经典", "补番",
})
