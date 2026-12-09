// Frozen Research Benchmark Tables (verified from research/results/freeze/e2e_freeze_verification.json)
export const TRACK_A_HEADERS = [
  "方案", "Hit@20", "Recall@20", "NDCG@20", "Unseen N@20", "新作 NewH@20", "长尾 NicheR@20", "覆盖率 Cov@20", "多样性 ILD", "CPU 延迟 p50"
];

export const TRACK_A_ROWS = [
  { cells: ["现网基线 Core 2.3 (B=300)", "0.2900", "0.0426", "0.0347", "0.0343", "0.0880", "0.0059", "0.2174", "0.4869", "—"], highlight: false },
  { cells: ["未压缩全量 768D Day-0 Hybrid", "0.6040", "0.1506", "0.1159", "0.1168", "0.3509", "0.0511", "0.1043", "0.5236", "—"], highlight: false },
  { cells: ["压缩包 Adaptive Hybrid (B=300)", "0.5964", "0.1466", "0.1143", "0.1155", "0.3262", "0.0439", "0.0898", "0.5230", "16.9 ms"], highlight: false },
  { cells: ["压缩包 Adaptive Hybrid (B=500)", "0.5964", "0.1466", "0.1143", "0.1155", "0.3262", "0.0439", "0.0898", "0.5230", "18.1 ms"], highlight: false },
  { cells: ["Core 3.0 Pareto 压缩包 (B=500 正式默认)", "0.6138", "0.1489", "0.1160", "0.1171", "0.3885", "0.0593", "0.1053", "0.5333", "21.4 ms"], highlight: true },
];

export const TRACK_B_HEADERS = [
  "训练体系 & 推理方案", "Hit@20", "Recall@20", "NDCG@20", "Unseen N@20", "Post23 Rec@20", "≥26-06 NewH@20", "长尾 NicheR@20", "覆盖率 Cov@20", "全冷启 CPU p50"
];

export const TRACK_B_ROWS = [
  { cells: ["Fresh2026_Decay3y · Adaptive (B=300)", "0.5722", "0.1070", "0.0953", "0.1020", "0.1097", "0.1867", "0.0048", "0.0865", "—"], highlight: false },
  { cells: ["Fresh2026_Decay3y · Pareto (B=500 · 纯自维护正式版)", "0.5896", "0.1058", "0.0941", "0.1008", "0.1123", "0.2525", "0.0350", "0.0994", "32.8 ms"], highlight: true },
  { cells: ["Mixed2026_Decay2y · Adaptive (B=300)", "0.5734", "0.1069", "0.0946", "0.1021", "0.1076", "0.1890", "0.0065", "0.0919", "—"], highlight: false },
  { cells: ["Mixed2026_Decay2y · Pareto (B=500 · 历史混合参考)", "0.5863", "0.1062", "0.0938", "0.1007", "0.1093", "0.2507", "0.0471", "0.1050", "33.5 ms"], highlight: false },
];

export const ALGO_META = {
  pareto: { name: "Core 3.0 Pareto", badge: "正式默认", desc: "EDLAE + Mult-VAE++ + ALS++ + Core 2.3 五路召回 (B=500) + 零样本新作桥 + DCG 感知新番/长尾保底重排" },
  hybrid: { name: "Core 3.0 Hybrid", badge: "纯融合", desc: "活跃度自适应四路协同语义融合 + 零样本新作桥（不启用 Pareto 探索槽）" },
  edlae: { name: "EDLAE Compact", badge: "闭式线性", desc: "Steck (KDD 2020) Dropout 去噪闭式线性自编码器，SVD-192 + Top-80 稀疏残差 + 符号对齐内容桥" },
  multvae: { name: "Mult-VAE++", badge: "深度变分", desc: "双通道正/负反馈稀疏编码器 + 余弦温度解码器 + EmbeddingGemma 零样本桥" },
  als: { name: "ALS++", badge: "矩阵分解", desc: "128D 对数置信度与度缩放正则 GPU ALS，支持在线闭式 Fold-In 与零样本因子补全" },
  core23: { name: "Core 2.3", badge: "语义基线", desc: "番迹现网内容基线：EmbeddingGemma 256D 球面多簇画像 + 标签/主创/口碑 + MMR 多样化" },
};

// Track C: User Interest Similarity & Similar-User Retrieval Benchmark (verified from research/results/user_similarity/user_similarity_benchmark.json)
export const TRACK_C_HEADERS = [
  "画像表征方案", "50/50 拆半 R@1", "拆半 MRR", "ROC-AUC", "Cohen's d", "时序拆半 MRR", "未来同好 R@10", "kNN 未来 N@20", "枢纽 Gini ↓", "校准 ECE ↓"
];

export const TRACK_C_ROWS = [
  { cells: ["Semantic Raw (EmbeddingGemma 256D)", "0.1008", "0.1454", "0.6838", "0.43", "0.0324", "0.7147", "0.1030", "0.748", "—"], highlight: false },
  { cells: ["Semantic Centered (中心化 256D)", "0.1277", "0.1887", "0.8599", "1.54", "0.0469", "0.6824", "0.1008", "0.666", "—"], highlight: false },
  { cells: ["EDLAE IDF+桥 Centered (192D)", "0.2952", "0.3867", "0.9645", "2.70", "0.0565", "0.6291", "0.1032", "0.540", "—"], highlight: false },
  { cells: ["Mult-VAE++ Centered (256D)", "0.4738", "0.5567", "0.9744", "3.02", "0.1413", "0.6373", "0.1048", "0.510", "—"], highlight: false },
  { cells: ["ALS++ Bridged Centered (128D)", "0.5516", "0.6251", "0.9776", "3.09", "0.1647", "0.6013", "0.0985", "0.515", "—"], highlight: false },
  { cells: ["旧版 576D 基线 (未中心化/无 VAE)", "0.3781", "0.4561", "0.8944", "1.63", "0.0644", "0.6487", "0.1079", "0.622", "0.2932"], highlight: false },
  { cells: ["三路协同 CF Centered (ED+MV+ALS)", "0.5516", "0.6278", "0.9807", "3.21", "0.1599", "0.6260", "0.1033", "0.522", "—"], highlight: false },
  { cells: ["四路自适应融合 + 逻辑校准 (研究推荐)", "0.5639", "0.6378", "0.9801", "3.16", "0.1665", "0.6391", "0.1039", "0.533", "0.0229"], highlight: true },
];

export const USER_SIM_MODE_META = {
  hybrid: { name: "四路自适应融合", badge: "研究推荐", desc: "中心化 EmbeddingGemma + EDLAE + Mult-VAE++ + ALS++ 自适应融合 + 逻辑回归校准" },
  cf: { name: "三路协同画像", badge: "纯协同", desc: "中心化 ALS++ (0.55) + Mult-VAE++ (0.33) + EDLAE (0.12) 协同隐空间" },
  semantic: { name: "语义画像", badge: "EmbeddingGemma", desc: "中心化 EmbeddingGemma 256D 语义质心 + 多兴趣簇对齐" },
  als: { name: "ALS++ 128D", badge: "矩阵分解", desc: "128D 闭式加权矩阵分解 Fold-In（含零样本桥）" },
  multvae: { name: "Mult-VAE++ 256D", badge: "深度变分", desc: "双通道正/负反馈变分编码器（最低枢纽偏差）" },
  edlae: { name: "EDLAE 192D", badge: "去噪线性", desc: "IDF 加权去噪自编码器 + 零样本语义桥" },
  legacy576: { name: "旧版 576D 基线", badge: "历史对照", desc: "早期未中心化 576D 拼接基线（无 Mult-VAE++ 与分数校准）" },
};
