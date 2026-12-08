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
