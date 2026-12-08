# Recommendation Core 3.0 研究基线冻结与迁移规格书（Research Baseline Freeze v1）

> **状态**：`FROZEN_RESEARCH_BASELINE`（研究探索正式收口，冻结为独立 `fanji-recommendation` 仓库迁移基准）
> **研究分支**：`research/recommendation-core-v3`（本地独立研究；未改动生产客户端 / 服务端代码，未部署服务器）
> **冻结日期**：2026-12-08
> **历史研究基线完整保留**：第一轮 [REPORT.md](REPORT.md) 与第二轮 [REPORT_PHASE2.md](REPORT_PHASE2.md) 原样留存。

---

## 1. 冻结目标与最终候选架构

本基线正式结束开放式算法探索，将 Recommendation Core 3.0 冻结为单一端到端验证通过的 **四层纯 NumPy/SciPy 零 PyTorch 推理架构**（配置见 [configs/core30_frozen_config.json](configs/core30_frozen_config.json)，导出与推理代码见 [src/core30_model_pack.py](src/core30_model_pack.py)）：

1. **协同与语义底座（4 路互补模型，三协同产物统一量化为 `fp16`）**：
   - **`EDLAE Compact`**：Steck (KDD 2020) 闭式去噪自编码器（`p=0.60`, `λ=80/120`, 负反馈扣减 `0.20`），压缩为 **`LowRank_SVD(r=192) + SparseResidual(topK=80)`**，并基于同一套 `lr_V.T` 拟合 **EmbeddingGemma 256D 零样本内容桥**（`reg=30.0`），兼顾精确近邻与零交互新作评分。
   - **`Mult-VAE++`**：双通道正/负反馈稀疏查表编码器（`H=512, D=256`, `LayerNorm + SiLU`, 导出时剥离仅训练期使用的 `enc_logvar`）+ 温度缩放余弦解码器（`τ=0.12`）+ **EmbeddingGemma 256D 零样本内容桥**（`reg=20.0`）。
   - **`ALS++`**：度缩放正则 + 对数置信度 GPU ALS（`d=128, reg=0.10, deg_power=0.15, α=18.0, iter=14`），导出仅存热作品因子与脊回归映射矩阵，加载时 5 ms 内零样本补全冷作品因子。
   - **`Core 2.3 (EmbeddingGemma 256D)`**：复用番迹现网内容语义、标签亲和度与贝叶斯质量先验（严格对齐 `vectorVersion = 1796175844012`）。
2. **Stage 1：五路有界多路召回（冻结默认 `B = 500`；关闭 Pareto 时 `B = 300` 无损）**：
   - 按轮询配额联合：`EDLAE (0.38)` + `Mult-VAE++ (0.28)` + `ALS++ (0.20)` + `Core 2.3 (0.16)` + `Zero-Shot New-Item Bridge (0.18)`。
3. **Stage 2：用户活跃度自适应 Day-0 融合（零测试窗监督标签）**：
   - 暖作品：冷启动用户（`≤14` 部）`w_content=0.22`，中等（`15~49`）`0.14`，活跃（`>49`）`0.08`；协同内部 `0.50·EDLAE + 0.34·MultVAE++ + 0.16·ALS++`。
   - 零交互真新作：`0.82 × (0.42·MultVAE_Bridge + 0.26·EDLAE_Bridge + 0.14·ALS_Bridge + 0.18·Core23)`。
4. **Stage 3：DCG 感知 Pareto 重排 + 番迹主线系列折叠**：
   - 保持 Top-5 纯相关性（护住 MRR/NDCG）；若自然前 20 不足，则在新番槽 `[6, 12]` 补足 `≥2` 部真新作、在长尾槽 `[14, 17, 19]` 补足 `≥3` 部真长尾，其余槽位施加温和 MMR（`λ=0.92`）；强制执行 **0 NSFW、0 重复系列、0 续作泄漏、0 已入坑系列泄漏**。
5. **用户相似度空间（576D）**：`0.40·L2(EDLAE_SVD_192D) ∥ 0.25·L2(ALS_128D) ∥ 0.35·L2(Core23_256D)`。

---

## 2. 压缩模型包统一端到端验证结果

由 [src/p3_01_e2e_freeze_verification.py](src/p3_01_e2e_freeze_verification.py) 执行真实训练 → `fp16` 落盘导出 → SHA-256 完整性与目录版本校验 → **纯 NumPy/SciPy CPU 重载（零 PyTorch 依赖）** → 有界召回与完整排序链验证，原始证据见 [results/freeze/e2e_freeze_verification.json](results/freeze/e2e_freeze_verification.json)。

### 2.1 三套冻结模型包体积、加载、内存与训练成本

| 冻结模型包 | 训练集 | 磁盘总占用 (`fp16`) | 分文件体积 (`EDLAE / MultVAE / ALS`) | 纯 CPU 冷加载 | 内存占用 | RTX 5070 联合训练耗时 | SHA-256 清单 |
|---|---|---:|---|---:|---:|---:|---|
| `core30-freeze-tcut2022-v1` | `bangumi15M` 切分 `2022-07` (`91.5k` 人) | **56.09 MB** | `15.9 / 32.3 / 7.9 MB` | **0.15 s** | 176.4 MB | 125.0 s | [pack_manifest_tcut2022.json](results/freeze/pack_manifest_tcut2022.json) |
| **`core30-freeze-fresh2026-v1`** | 自维护新版 `Fresh_Decay3y` (`13.7k` 预切分人) | **53.51 MB** | `15.0 / 30.5 / 7.9 MB` | **0.17 s** | 171.4 MB | **27.1 s** | [pack_manifest_fresh2026.json](results/freeze/pack_manifest_fresh2026.json) |
| **`core30-freeze-mixed2026-v1`** | 混合衰减 `Mixed_Decay2y` (`128k` 人) | **72.53 MB** | `21.2 / 43.4 / 7.9 MB` | **0.20 s** | 207.8 MB | 183.8 s | [pack_manifest_mixed2026.json](results/freeze/pack_manifest_mixed2026.json) |

### 2.2 端到端质量与推理延迟对照（严格自磁盘重载后纯 CPU 实测）

#### Track A：零泄漏公平历史基准（`T_cut = 2022-07-01`, `air_date ≤ 2023-05-07`, `5,000` 测试用户, `935` 真新作）

| 推理链路配置 | `Hit@20` | `Rec@20` | `NDCG@20` | `Unseen N@20` | `NewH@20` | `NicheR@20` | `Cov@20` | `ILD` | 协同+排序 CPU `p50 / p95` | 确定性 / 0 违例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 参考：现网 `Core23_ProdBudget300` | 0.2900 | 0.0426 | 0.0347 | 0.0343 | 0.0880 | 0.0059 | 0.2174 | 0.4869 | — | 通过 |
| 参考：未压缩全量 768D `Day0_UnsupHybrid` | 0.6040 | 0.1506 | 0.1159 | 0.1168 | 0.3509 | 0.0511 | 0.1043 | 0.5236 | — | 通过 |
| `Pack_Adaptive_Full`（压缩包全量） | 0.5964 | 0.1466 | 0.1143 | 0.1155 | 0.3262 | 0.0439 | 0.0898 | 0.5230 | 16.5 / 34.9 ms | 通过 |
| `Pack_Adaptive_B300`（压缩包 300 预算） | 0.5964 | 0.1466 | 0.1143 | 0.1155 | 0.3262 | 0.0439 | 0.0898 | 0.5230 | 16.9 / 45.3 ms | 通过 |
| `Pack_Adaptive_B500`（压缩包 500 预算） | 0.5964 | 0.1466 | 0.1143 | 0.1155 | 0.3262 | 0.0439 | 0.0898 | 0.5230 | 18.1 / 37.1 ms | 通过 |
| `Pack_Pareto_B300`（压缩包 300+Pareto） | 0.5800 | 0.1301 | 0.1051 | 0.1066 | 0.3676 | 0.0934 | 0.1339 | 0.5521 | 21.3 / 49.9 ms | 通过 |
| **`Pack_Pareto_B500`（冻结默认完整链路）** | **0.6138** | **0.1489** | **0.1160** | **0.1171** | **0.3885** | **0.0593** | **0.1053** | **0.5333** | **21.4 / 54.4 ms** | **100% 确定 / 0 违例** |

- **全冷启动端到端纯 CPU 延迟（含实时构建 Core 2.3 画像 + 语义打分 + 三协同 + 召回 + Pareto + 折叠）**：Track A `p50 = 56.0 ms`（含 500+ 部重度用户）；Track B 现代真实用户 **`p50 = 32.8 ~ 33.5 ms, p95 = 73.5 ~ 74.3 ms`**。

#### Track B：现代 2026-H2 基准（`T_cut_fresh = 2026-06-01`, `2,473` 测试用户, `1,000` Unseen Fold-In）

| 模型包与配置 | `Hit@20` | `Rec@20` | `NDCG@20` | `Unseen N@20` | `Post23 Rec@20` | `≥26-06 NewH@20` | `NicheR@20` | `Cov@20` | `ILD` | 含 Core 2.3 冷启动 `p50 / p95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Fresh2026_Decay3y` — `Adaptive_B300`** | 0.5722 | 0.1070 | 0.0953 | 0.1020 | 0.1097 | 0.1867 | 0.0048 | 0.0865 | 0.5151 | — |
| **`Fresh2026_Decay3y` — `Pareto_B500`（纯自维护推荐）** | **0.5896** | 0.1058 | **0.0941** | **0.1008** | **0.1123** | **0.2525** | 0.0350 | 0.0994 | 0.5230 | **32.8 / 73.5 ms** |
| **`Mixed2026_Decay2y` — `Adaptive_B300`** | 0.5734 | 0.1069 | 0.0946 | 0.1021 | 0.1076 | 0.1890 | 0.0065 | 0.0919 | 0.5152 | — |
| **`Mixed2026_Decay2y` — `Pareto_B500`（近期生产推荐）** | **0.5863** | **0.1062** | **0.0938** | **0.1007** | **0.1093** | **0.2507** | **0.0471 (+35%)** | **0.1050** | **0.5236** | **33.5 / 74.3 ms** |

### 2.3 端到端验证捕获并固化的两项关键工程发现

1. **EDLAE 压缩奇异向量符号对齐（已修复并加单测回归）**：压缩 SVD（`torch.svd_lowrank`）与独立内容桥 SVD（`torch.linalg.svd`）存在随机符号反转，导致首跑 `NewH@20` 掉至 `0.1941`。改为直接在 `edlae.lr_V.T` 上拟合脊回归（`fit_aligned_edlae_bridge`）后，`Pack_Adaptive_B300` 立刻恢复至 `NDCG@20=0.1143`（`98.6%` 未压缩保持率）且 **`Pack_Pareto_B500` 以 `0.1160` 反超未压缩基准**。
2. **Pareto 重排场景下 `B=500` 必须替代 `B=300` 作为默认预算**：纯融合场景下 `B=300 == B=500 == Full`（零损耗）；但引入 Stage 3 主线折叠 + Pareto + MMR 后，300 条原始作品折叠系列后仅剩 ~115 个不重复系列，导致长尾/新番保底槽被迫下探弱候选（Track B `NDCG@20` 从 `0.0941` 跌至 `0.0826`）；放宽至 **`B=500`** 后折叠系列达 ~220+ 个，`Hit@20 / NDCG@20 / Post23R / NewH@20` 全面回升且单用户延迟仅增 `< 2 ms`。

---

## 3. 自主数据集增量维护、周期性完整对账与边界审计

### 3.1 数据版本与维护机制（[src/p2_collector_v0.py](src/p2_collector_v0.py) + [src/pipeline_v3.py](src/pipeline_v3.py)）

- **冻结基准快照**：`fanji-fresh-202612`（[results/phase2/fresh_dataset_manifest.json](results/phase2/fresh_dataset_manifest.json)），覆盖 **`20,048` 名有效匿名用户、`5,228,107` 条去重非 NSFW 交互**，2023-05 以来全站评分 `≥100` 新番 `≥20` 交互覆盖率 **`100.0%`**。
- **日常增量更新（周度）**：`python -m src.p2_collector_v0 fetch --incremental --refresh-age-days 7` 利用 Bangumi `v0` 接口按 `updated_at DESC` 排序特性，命中 `ts <= seen_max_ts` 立即早停（实测 `6.4 users/s`，2 万用户约 `50 分钟`）。
- **周期性完整对账（滚动 60 天周期）**：新增 `python -m src.p2_collector_v0 reconcile --reconcile-age-days 60 --max-users 2500 --max-pages 4`（每周滚动对账约 1/9 用户池），以 `seen_max_ts=0` 重拉全量页并生成 `reconcile_full_*.parquet`，解决增量早停无法感知“取消收藏/删条目”的盲区。
  - **窗口安全墓碑规则（`apply_reconciliation_tombstones`）**：未触及翻页上限的用户全量替换、精确清除已删条目；触及翻页上限（`≥350` 条）的超高活跃用户仅清除 `updated_at ≥ min_rec_ts` 窗口内消失的条目，严格保护翻页窗之前的早期历史不被误删。
  - **运维约束**：周期性完整对账的 `--max-pages` 须 `≥` 初始采集的 `--max-pages`（冻结统一为 `4` 页 / 400 条），避免跨页宽对账产生截断边界噪声。

### 3.2 采集状态库与匿名训练数据边界核查

执行机械化边界核查命令 `python -m src.p2_collector_v0 audit-boundary`（完整报告见 [results/freeze/collector_boundary_audit.json](results/freeze/collector_boundary_audit.json)），结论 **`boundary_audit_passed = true`**：

| 隔离域 | 物理路径（均位于根 `.gitignore` 忽略目录） | 允许内容 | 核查结果 |
|---|---|---|---|
| **Collector Zone（采集调度域，严禁导出与入库）** | `_rec_v3_work/fresh_v0/collector_state.sqlite3`<br>`_rec_v3_work/fresh_v0/local_anon_salt.txt` | 仅存调度用 `user_key`、分层来源、增量游标 `seen_max_ts`、`full_reconciled_at` 与本地不可逆加盐盐值 | 已验证处于忽略目录内；`done_valid = 20,048`（`post2023_new=6,190`, `mid_niche=10,096`, `classic_mainstream=3,762`）；已完成 25 人实盘对账演练 |
| **Anonymous Training Zone（匿名训练域，供离线训练消费）** | `_rec_v3_work/fresh_v0/shards/*.parquet`<br>`_rec_v3_work/fresh_v0/snapshots/<ver>/` | 严格白名单 5 列：`anon_user_hash`（16 位小写 hex）、`subject_id`、`status (1..5)`、`rating (0..10)`、`updated_at` | `schema_violations = 0`、`bad_hash_format = 0`、`raw_user_key_leak = 0`、`nsfw_or_unmapped = 0`、`bad_status/rating = 0`、`done_valid` 与分片哈希 `20,048 == 20,048` 精确零偏差、manifest 中 `salt/user_key` 泄漏 `= 0` |

---

## 4. 历史数据混合与时间评估的剩余限制（显式披露）

以下限制在迁移和生产化前必须持续知情并纳入演进路线，不作掩饰：

1. **历史数据混合（`bangumi15M` + `fanji-fresh`）的剩余限制**：
   - **跨源匿名用户不可去重**：`bangumi15M` 使用不可逆匿名整数 ID，无法与 `fanji-fresh` 的加盐哈希做跨源用户身份合并；同一真实用户若同时落入两库，在 2008–2023 年段可能出现重复行。在 `Mixed_Decay2y`（2 年半衰期）下，2023 年前历史边已衰减至 `≤ 25%` 权重，实际排序干扰极小，且对 2023-05 后新番为 0 重复；**长期规划**是将自维护用户池平滑扩充至 `35k~40k` 后完全退役 `bangumi15M`。
   - **历史公开包再分发许可不明**：Kaggle `bangumi15M` 未声明宽松商用再分发协议，因此**不得**随独立仓库或客户端分发原始交互数据，仅限内部离线基线对照与过渡期受控训练输入，线上产出仅含不可逆聚合参数矩阵。
2. **离线时间评估的剩余限制**：
   - **`updated_at` 语义偏移**：Bangumi `v0` 接口返回的 `updated_at` 是最后修改时间而非首次观看时间，用户多年后补打分/改状态会让老番落入近期时间窗。
   - **超高活跃用户翻页截断**：`max_pages = 4`（每用户最近 400 条）会截断收藏超过 400 部用户的远古历史（在当前样本中占比约 18%），可能略低估其极早期冷门老番共现。
   - **跨版本目录系列入口漂移**：所有离线评测均基于 2026 快照的 `entry_idx_for_item`（例如《孤独摇滚！》在 2026 目录中存在剧场总集篇与 TV 条目归并现象），与 2022–2023 当年真实目录存在极少量条目映射差异。
   - **离线收藏完成 ≠ 线上点击/曝光满意度**：离线指标无法直接测量首屏观感、疲劳度与曝光去重效果；后续在独立 `fanji-recommendation` 仓灰度接入后，仍需以真实点击率、收藏转化率与负面反馈（不感兴趣/抛弃率）做线上 A/B 验收。

---

## 5. 可复现训练环境与 `Core30ModelPack` 导出契约

### 5.1 锁定训练环境与零 PyTorch 推理契约

- **训练环境锁定**：Python `3.12.13` + PyTorch `2.11.0+cu128`（RTX 5070 12 GB）+ NumPy `2.5.5` + SciPy `1.18.1` + Pandas `3.1.2` + scikit-learn `1.9.1`，完整 23 项依赖版本锁见 [requirements-lock.txt](requirements-lock.txt) 与 [configs/training_env_snapshot.json](configs/training_env_snapshot.json)。
- **推理运行时最小依赖**：**仅需 `numpy` + `scipy`（`pytorch_required_at_serving = false`）**，可直接部署在低内存 CPU 容器（650 MB 预算下占用仅 ~200 MB RAM，冷启 0.2 s）。

### 5.2 二进制模型包导出规范（`pack_format = core30-fp16-v1`）

每个发布版本目录包含 4 个不可变文件，加载前必须通过 `verify_pack_integrity(pack_dir, catalog)` 校验：

| 文件名 | 格式与核心键 | 精度 | 典型体积 |
|---|---|---|---|
| `pack_manifest.json` | `schema_version=1`, `model_version`, `dataset_version`, `catalog_vector_version`, `catalog_base_sha256`, `models`, `serving_defaults`, `artifacts.{bytes, sha256}` | UTF-8 JSON | ~3 KB |
| `edlae_compact.npz` | `active_items (i32)`, `lr_U (f16, m×192)`, `lr_V (f16, 192×m)`, `res_{indptr,indices,data(f16)}`, `bridge_W (f16, 256×192)`, `item_train_counts (i32)` | `fp16` | 15.0–21.2 MB |
| `multvae_fp16.npz` | `active_items (i32)`, `tau (f32)`, `use_neg_channel (bool)`, `enc_pos_w (f16, m×512)`, `enc_neg_w (f16, m×512)`, `ln1_{w,b} (f32)`, `enc_mu_{w(f16),b(f32)}`, `item_dec_norm (f16, m×256)`, `item_bias (f32)`, `bridge_W (f16, 256×256)` | `fp16` | 30.5–43.4 MB |
| `als_fp16.npz` | `factors=128`, `regularization/deg_reg_power/alpha/log_conf`, `item_factors (f16, N×128)`, `YtY_reg (f32, 128×128)`, `item_deg (i32, N)`, `bridge_W (f16, 256×128)` | `fp16` | 7.9 MB |

---

## 6. 迁移至独立 `fanji-recommendation` 仓库准备清单

后续新建独立 `fanji-recommendation` 仓库时，直接按以下边界切分迁移，保持主工程客户端零侵入：

| 目标模块 | 迁移源文件（自 `research/recommendation-core-v3/`） | 职责边界 |
|---|---|---|
| `collector/`（离线采集域） | `src/p2_collector_v0.py` | 仅部署在离线任务机；独占 `collector_state.sqlite3` 与 `local_anon_salt.txt`；输出匿名 Parquet 分片并强制跑通 `audit-boundary` |
| `training/`（离线训练与打包域） | `src/pipeline_v3.py`, `src/p2_models_advanced.py`, `src/core30_model_pack.py` (export), `configs/core30_frozen_config.json`, `requirements-lock.txt` | 仅消费匿名分片 + 番迹冻结 `EmbeddingGemma 256D` 快照；周度训练并导出带 SHA-256 的 `Core30ModelPack`，通过离线质量门禁后发布对象存储 |
| `serving/`（线上无状态推理域） | `src/core30_model_pack.py` (`Core30ServingEngine` + `verify_pack_integrity`), `src/catalog.py`, `src/core23_baseline.py` | **仅依赖 NumPy/SciPy（无 PyTorch、无 SQLite、无原始用户库）**；启动校验 `pack_manifest.json` + `catalog_vector_version`；提供 `<35 ms p50` 无状态 Fold-In Top-K 与用户相似度 API |
| `tests/`（持续回归守卫） | `tests/test_pipeline_v3.py`, `tests/test_p2_collector.py`, `tests/test_core30_model_pack.py` | 保障匿名化、窗口安全对账、SHA-256 篡改拦截、纯 NumPy 数值对齐、确定性与 0 NSFW/0 重复不变量 |
| 客户端协议（番迹主工程，暂不动） | — | 继续维持现有薄接口与端内收藏提交；不传输全量目录，仅按既有边界接收推荐结果或增量资产 |

---

## 7. 冻结验收状态

- **自动化测试（7/7 通过）**：`test_pipeline_v3.py`（3）+ `test_p2_collector.py`（2）+ `test_core30_model_pack.py`（2，含 PyTorch vs 纯 NumPy 数值对齐、SHA-256 篡改拦截、窗口安全对账与零违例不变量）。
- **生产边界守卫**：`node scripts/check-recommendation-architecture.mjs` 通过，生产代码零改动。
- **采集隐私边界审计**：`audit-boundary` 实测通过（[results/freeze/collector_boundary_audit.json](results/freeze/collector_boundary_audit.json)）。
