import { ALGO_META, TRACK_A_HEADERS, TRACK_A_ROWS, TRACK_B_HEADERS, TRACK_B_ROWS } from "./benchmark-data.js";

// Production API base (override via ?api=http://127.0.0.1:8088 for local testing)
const urlParams = new URLSearchParams(window.location.search);
const API_BASE = (urlParams.get("api") || "https://snapshot.junmeng.work").replace(/\/$/, "");
const API = (path) => `${API_BASE}/recommend/v3${path}`;

const CARD_FEEDBACK = {
  very_accurate: "非常精准", interested: "感兴趣", neutral: "无感", not_interested: "不感兴趣",
};

const CARD_FEEDBACK_ICONS = { very_accurate: "✦", interested: "♡", neutral: "⊖", not_interested: "⊗" };

const state = {
  activeTab: "lab",
  activeAlgo: "pareto",
  compareMode: false,
  compareRightAlgo: "core23",
  lastPayload: null,       // { username } or { presetId }
  compareData: null,       // response from /compare
  blindToken: null,
  blindVoted: false,
  simMode: "hybrid",
  simSubjectId: null,
  statusData: null,
  cardVotes: new Map(),
  pendingVotes: new Set(),
  feedbackStats: null,
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function apiJson(path, options = {}) {
  const res = await fetch(API(path), {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.message || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function showError(msg) {
  const el = $("error-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function renderBenchmarkTables() {
  const build = (tableId, headers, rows) => {
    const t = $(tableId);
    const thead = `<thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>`;
    const tbody = `<tbody>${rows
      .map(
        (r) =>
          `<tr class="${r.highlight ? "highlight-row" : ""}">${r.cells
            .map((c) => `<td>${esc(c)}</td>`)
            .join("")}</tr>`
      )
      .join("")}</tbody>`;
    t.innerHTML = thead + tbody;
  };
  build("table-track-a", TRACK_A_HEADERS, TRACK_A_ROWS);
  build("table-track-b", TRACK_B_HEADERS, TRACK_B_ROWS);
}

function renderAlgoPills() {
  const container = $("algo-pills");
  container.innerHTML = Object.entries(ALGO_META)
    .map(
      ([id, m]) => `
      <button class="pill-btn ${state.activeAlgo === id ? "active" : ""}" data-algo="${id}">
        <span>${esc(m.name)}</span>
      </button>`
    )
    .join("");
  container.querySelectorAll("[data-algo]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeAlgo = btn.dataset.algo;
      renderAlgoPills();
      renderLabResults();
    });
  });
}

function renderCover(card, rank) {
  const fallback = `<div class="cover-fallback">${esc(card.title.slice(0, 14))}</div>`;
  const img = card.coverUrl
    ? `<img src="${esc(card.coverUrl)}" alt="${esc(card.title)}" loading="lazy" referrerpolicy="no-referrer" onerror="this.remove();" />`
    : "";
  return `
    <div class="cover-wrap">
      ${img}${fallback}
      ${rank ? `<span class="rank-badge">#${rank}</span>` : ""}
    </div>`;
}

function renderAnimeCard(card, rank, opts = {}) {
  const exp = card.explanation || null;
  const sim = card.similarity || null;
  const badges = [];
  if (exp?.isZeroShotBridge || sim?.isZeroShotBridge || card.isZeroShotBridge) {
    badges.push(`<span class="tag-pill blue">零样本内容桥新作</span>`);
  }
  if (exp?.paretoSlot === "new_discovery") {
    badges.push(`<span class="tag-pill orange">Pareto 新番槽</span>`);
  } else if (exp?.paretoSlot === "niche_discovery" || exp?.isNiche) {
    badges.push(`<span class="tag-pill green">长尾口碑发掘</span>`);
  }
  (card.tags || []).slice(0, 3).forEach((t) => badges.push(`<span class="tag-pill">${esc(t)}</span>`));

  let explainHtml = "";
  if (exp && !opts.hideExplain) {
    const ch = exp.channels || {};
    const anchorsHtml = (exp.anchors || []).length
      ? `<div style="margin-top:4px;color:var(--muted);">锚点作品：${exp.anchors
          .map((a) => `《${esc(a.title)}》${a.userRating ? `(${a.userRating}★)` : ""}`)
          .join(" · ")}</div>`
      : "";
    const bar = (label, val) => {
      const pct = Math.max(0, Math.min(100, Math.round((val || 0) * 100)));
      return `
        <div class="ch-bar-item">
          <div>${label} <strong>${pct}%</strong></div>
          <div class="ch-bar-track"><div class="ch-bar-fill" style="width:${pct}%"></div></div>
        </div>`;
    };
    explainHtml = `
      <div class="explain-box">
        <div class="explain-summary">${esc(exp.summary)}</div>
        ${anchorsHtml}
        <div class="channel-bars">
          ${bar("EDLAE", ch.edlae)}
          ${bar("VAE++", ch.multvae)}
          ${bar("ALS++", ch.als)}
          ${exp.isZeroShotBridge ? bar("Bridge", ch.bridge) : bar("Core2.3", ch.core23)}
        </div>
      </div>`;
  } else if (sim) {
    const shared = (sim.sharedTags || []).length
      ? `<div style="margin-top:4px;color:var(--muted);">共同标签：${sim.sharedTags.map(esc).join(" / ")}</div>`
      : "";
    explainHtml = `
      <div class="explain-box">
        <div class="explain-summary">综合相似度 ${(sim.score * 100).toFixed(1)}% · 协同 ${(sim.cfSim * 100).toFixed(1)}% · 语义 ${(sim.semanticSim * 100).toFixed(1)}%</div>
        ${shared}
      </div>`;
  }

  const token = card.feedbackToken;
  const footerHtml = opts.hideActions
    ? `<div class="card-footer">
         <a class="btn btn-ghost btn-sm" href="${esc(card.bgmUrl)}" target="_blank" rel="noopener">Bangumi 条目 ↗</a>
         <span class="muted" style="font-size:12px;">ID ${card.subjectId}</span>
       </div>`
    : `<div class="card-footer">
         ${token ? `<div class="vote-group" data-feedback-token="${esc(token)}" role="group" aria-label="评价推荐质量">
           ${Object.entries(CARD_FEEDBACK).map(([vote, label]) =>
             `<button type="button" class="vote-btn" data-vote="${vote}" aria-pressed="false"><span aria-hidden="true">${CARD_FEEDBACK_ICONS[vote]}</span> ${label}</button>`
           ).join("")}
         </div>` : ""}
         <div style="display:flex;gap:6px;align-items:center;">
           <button class="vote-btn" data-jump-similar="${card.subjectId}">查相似</button>
           <a class="vote-btn" href="${esc(card.bgmUrl)}" target="_blank" rel="noopener">BGM ↗</a>
         </div>
       </div>`;

  return `
    <article class="anime-card">
      <div class="card-top">
        ${renderCover(card, rank)}
        <div class="card-body">
          <div class="card-title-row">
            <h4 class="card-title">${esc(card.title)}</h4>
            <span class="score-badge">★ ${card.score ? card.score.toFixed(1) : "—"}</span>
          </div>
          ${card.name && card.name !== card.title ? `<div class="card-orig">${esc(card.name)}</div>` : ""}
          <div class="card-meta">
            <span>${esc(card.date || "未知日期")}</span>
            <span>${esc(card.platform || "")}</span>
            ${card.studio ? `<span>${esc(card.studio)}</span>` : ""}
            <span>${(card.ratingTotal || 0).toLocaleString()} 人评分</span>
          </div>
          <div class="card-badges">${badges.join("")}</div>
        </div>
      </div>
      ${explainHtml}
      ${footerHtml}
    </article>`;
}

function updateFeedbackButtons() {
  document.querySelectorAll("[data-feedback-token]").forEach((group) => {
    const token = group.dataset.feedbackToken;
    group.querySelectorAll("[data-vote]").forEach((btn) => {
      btn.disabled = state.pendingVotes.has(token);
      btn.setAttribute("aria-pressed", String(state.cardVotes.get(token) === btn.dataset.vote));
    });
  });
}

async function restoreCardFeedback(data) {
  const tokens = Object.values(data.results).flatMap((result) => result.items.map((card) => card.feedbackToken)).filter(Boolean);
  if (!tokens.length) return;
  try {
    const { votes } = await apiJson("/feedback", {
      method: "POST", body: JSON.stringify({ kind: "card_status", feedbackTokens: tokens }),
    });
    if (state.compareData !== data) return;
    Object.entries(votes).forEach(([index, vote]) => {
      const token = tokens[index];
      if (token && !state.pendingVotes.has(token) && !state.cardVotes.has(token)) state.cardVotes.set(token, vote);
    });
    updateFeedbackButtons();
  } catch {
    // Cached cards remain readable when the feedback query fails.
  }
}

function bindCardInteractions(root) {
  root.querySelectorAll("[data-feedback-token]").forEach((group) => {
    const token = group.dataset.feedbackToken;
    group.querySelectorAll("[data-vote]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const vote = btn.dataset.vote;
        if (state.pendingVotes.has(token) || state.cardVotes.get(token) === vote) return;
        const result = state.compareData;
        state.pendingVotes.add(token);
        updateFeedbackButtons();
        showError("");
        try {
          const reply = await apiJson("/feedback", {
            method: "POST", body: JSON.stringify({ kind: "card_vote", feedbackToken: token, vote }),
          });
          if (state.compareData === result) {
            state.cardVotes.set(token, reply.vote);
            $("feedback-live").textContent = `已提交：${CARD_FEEDBACK[reply.vote]}`;
          }
        } catch (err) {
          if (state.compareData === result) showError(`反馈提交失败：${err.message}`);
        } finally {
          state.pendingVotes.delete(token);
          updateFeedbackButtons();
        }
      });
    });
  });
  updateFeedbackButtons();
  root.querySelectorAll("[data-jump-similar]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sid = Number(btn.dataset.jumpSimilar);
      switchTab("similar");
      loadSimilarAnime(sid);
    });
  });
}

function renderProfileBar(profile, totalLatencyMs) {
  const bar = $("user-profile-bar");
  if (!profile) {
    bar.classList.add("hidden");
    return;
  }
  const tierMap = { cold: "冷启动用户 (内容权重 22%)", medium: "中等活跃 (内容权重 14%)", active: "重度活跃 (内容权重 8%)" };
  const statusStr = Object.entries(profile.statusBreakdown || {})
    .map(([k, v]) => `${k} ${v}`)
    .join(" · ");
  bar.innerHTML = `
    <div>
      <strong>${esc(profile.displayName || "当前用户")}</strong>
      <span class="muted"> · 匹配 ${profile.matchedAnimeCount} 部非 NSFW 动画${profile.fetchedCount > profile.matchedAnimeCount && profile.totalAnimeOnBangumi ? `（已核查 ${profile.fetchedCount} 部公开收藏）` : ""} · ${tierMap[profile.activityTier] || ""} · ${profile.tasteClusters || 0} 个兴趣簇 · 6 算法总耗时 <strong>${totalLatencyMs} ms</strong></span>
      ${statusStr ? `<div class="muted" style="font-size:12px;margin-top:2px;">收藏构成：${esc(statusStr)}</div>` : ""}
    </div>
    <div class="profile-tags">
      ${(profile.topTags || []).slice(0, 6).map((t) => `<span class="tag-pill orange">${esc(t)}</span>`).join("")}
    </div>`;
  bar.classList.remove("hidden");
}

function renderLabResults() {
  const data = state.compareData;
  if (!data) return;

  $("lab-empty-state").classList.add("hidden");
  const singleGrid = $("rec-single-grid");
  const cmpWrap = $("rec-compare-wrap");
  const infoStrip = $("algo-info-strip");
  const overlapStrip = $("overlap-strip");

  const leftAlgo = state.activeAlgo;
  const leftRes = data.results[leftAlgo];
  const meta = ALGO_META[leftAlgo];
  infoStrip.innerHTML = `
    <div><strong>${esc(meta.name)}</strong>（${esc(meta.badge)}）— ${esc(meta.desc)}</div>
    <div class="muted">单方案耗时 <strong>${leftRes.latencyMs} ms</strong> · 零样本新作 <strong>${leftRes.zeroShotNewCount}</strong> 部 · 长尾冷门 <strong>${leftRes.nicheCount}</strong> 部</div>`;
  infoStrip.classList.remove("hidden");

  if (!state.compareMode) {
    cmpWrap.classList.add("hidden");
    overlapStrip.classList.add("hidden");
    singleGrid.innerHTML = leftRes.items.map((c, i) => renderAnimeCard(c, i + 1)).join("");
    singleGrid.classList.remove("hidden");
    bindCardInteractions(singleGrid);
  } else {
    singleGrid.classList.add("hidden");
    const rightAlgo = state.compareRightAlgo;
    const rightRes = data.results[rightAlgo];
    const jaccard = data.overlapMatrix?.[leftAlgo]?.[rightAlgo] ?? 0;
    overlapStrip.innerHTML = `当前对照：<strong>${esc(ALGO_META[leftAlgo].name)}</strong> vs <strong>${esc(ALGO_META[rightAlgo].name)}</strong> · Top-${leftRes.items.length} Jaccard 重合度：<strong>${(jaccard * 100).toFixed(1)}%</strong>（越低表示两套方案探索路径差异越显著）`;
    overlapStrip.classList.remove("hidden");

    $("compare-left-head").innerHTML = `<span>${esc(ALGO_META[leftAlgo].name)}</span><span class="muted" style="font-size:12px;">${leftRes.latencyMs} ms · 新作 ${leftRes.zeroShotNewCount} · 长尾 ${leftRes.nicheCount}</span>`;
    $("compare-right-head").innerHTML = `<span>${esc(ALGO_META[rightAlgo].name)}</span><span class="muted" style="font-size:12px;">${rightRes.latencyMs} ms · 新作 ${rightRes.zeroShotNewCount} · 长尾 ${rightRes.nicheCount}</span>`;
    $("compare-left-list").innerHTML = leftRes.items.map((c, i) => renderAnimeCard(c, i + 1)).join("");
    $("compare-right-list").innerHTML = rightRes.items.map((c, i) => renderAnimeCard(c, i + 1)).join("");
    cmpWrap.classList.remove("hidden");
    bindCardInteractions(cmpWrap);
  }
}

async function runCompare(payload) {
  state.lastPayload = payload;
  showError("");
  $("lab-empty-state").classList.add("hidden");
  $("rec-single-grid").classList.add("hidden");
  $("rec-compare-wrap").classList.add("hidden");
  $("lab-loading").classList.remove("hidden");
  $("btn-run-rec").disabled = true;

  try {
    const data = await apiJson("/compare", {
      method: "POST",
      body: JSON.stringify({ ...payload, topK: 20 }),
    });
    state.compareData = data;
    state.cardVotes.clear();
    restoreCardFeedback(data);
    renderProfileBar(data.userProfile, data.totalLatencyMs);
    renderLabResults();
  } catch (err) {
    showError(err.message);
    if (!state.compareData) $("lab-empty-state").classList.remove("hidden");
  } finally {
    $("lab-loading").classList.add("hidden");
    $("btn-run-rec").disabled = false;
  }
}

async function startBlindTest() {
  const inputUser = $("bgm-username").value.trim();
  const payload = inputUser ? { username: inputUser } : state.lastPayload || { presetId: "slice_of_life" };
  state.lastPayload = payload;
  showError("");
  $("blind-empty").classList.add("hidden");
  $("blind-stage").classList.add("hidden");
  $("blind-loading").classList.remove("hidden");
  $("blind-reveal-box").classList.add("hidden");

  const pairVal = $("blind-pair-select").value;
  const reqBody = { ...payload, topK: 15 };
  if (pairVal !== "random") reqBody.pair = pairVal.split(",");

  try {
    const data = await apiJson("/blind", { method: "POST", body: JSON.stringify(reqBody) });
    state.blindToken = data.blindToken;
    state.blindVoted = false;
    renderProfileBar(data.userProfile, "盲测");
    $("blind-head-a").textContent = "方案 A（隐藏算法名称）";
    $("blind-head-b").textContent = "方案 B（隐藏算法名称）";
    $("blind-list-a").innerHTML = data.listA.map((c, i) => renderAnimeCard(c, i + 1, { hideExplain: true, hideActions: true })).join("");
    $("blind-list-b").innerHTML = data.listB.map((c, i) => renderAnimeCard(c, i + 1, { hideExplain: true, hideActions: true })).join("");
    $("blind-vote-bar").classList.remove("hidden");
    $("blind-vote-bar").querySelectorAll("button").forEach((b) => (b.disabled = false));
    $("blind-stage").classList.remove("hidden");
  } catch (err) {
    showError(err.message);
    $("blind-empty").classList.remove("hidden");
  } finally {
    $("blind-loading").classList.add("hidden");
  }
}

async function submitBlindVote(winner) {
  if (!state.blindToken || state.blindVoted) return;
  $("blind-vote-bar").querySelectorAll("button").forEach((b) => (b.disabled = true));
  try {
    const res = await apiJson("/feedback", {
      method: "POST",
      body: JSON.stringify({ kind: "blind_vote", blindToken: state.blindToken, winner }),
    });
    state.blindVoted = true;
    const rev = res.revealed || {};
    const nameA = ALGO_META[rev.A]?.name || rev.A;
    const nameB = ALGO_META[rev.B]?.name || rev.B;
    $("blind-head-a").innerHTML = `<span>方案 A → <strong>${esc(nameA)}</strong></span>`;
    $("blind-head-b").innerHTML = `<span>方案 B → <strong>${esc(nameB)}</strong></span>`;
    const revBox = $("blind-reveal-box");
    revBox.innerHTML = `揭晓结果：方案 A 为 <strong>${esc(nameA)}</strong>，方案 B 为 <strong>${esc(nameB)}</strong>。你的匿名投票已计入下方统计！`;
    revBox.classList.remove("hidden");
    if (res.stats) renderScoreboard(res.stats);
  } catch (err) {
    showError(`投票提交失败：${err.message}`);
    $("blind-vote-bar").querySelectorAll("button").forEach((b) => (b.disabled = false));
  }
}

function renderScoreboard(stats = state.feedbackStats) {
  if (!stats?.cardBySource || !stats?.blindByAlgorithm) return;
  state.feedbackStats = stats;
  const source = $("feedback-source").value;
  const labels = { ...Object.fromEntries(Object.entries(ALGO_META).map(([id, meta]) => [id, meta.name])),
    similar_hybrid: "相似作品 · 融合", similar_cf: "相似作品 · 协同", similar_semantic: "相似作品 · 语义" };
  $("feedback-scoreboard").innerHTML = Object.entries(stats.cardBySource[source])
    .map(([id, counts]) => {
      const values = Object.entries(CARD_FEEDBACK).map(([vote, label]) => `<span>${label} <strong>${counts[vote]}</strong></span>`);
      return `<div class="stat-box">
        <div class="stat-box-title">${esc(labels[id] || id)}</div>
        <div class="feedback-counts">${values.join("")}</div>
      </div>`;
    }).join("");
  $("blind-scoreboard").innerHTML = Object.entries(ALGO_META)
    .map(([id, meta]) => {
      const { wins, losses, ties } = stats.blindByAlgorithm[id];
      const total = wins + losses + ties;
      const winRate = total ? `${Math.round(100 * wins / total)}%` : "暂无投票";
      return `<div class="stat-box">
        <div class="stat-box-title">${esc(meta.name)}</div><div class="stat-box-val">${winRate}</div>
        <div class="stat-box-sub">${wins} 胜 / ${losses} 负 / ${ties} 平</div>
      </div>`;
    }).join("");
}

async function loadScoreboard() {
  try {
    renderScoreboard(await apiJson("/feedback/stats"));
  } catch (err) {
    if (state.activeTab === "blind") showError(`评测统计加载失败：${err.message}`);
  }
}

async function loadSimilarAnime(subjectId) {
  state.simSubjectId = subjectId;
  $("sim-search-dropdown").classList.add("hidden");
  $("sim-query-card").classList.add("hidden");
  $("sim-results-grid").classList.add("hidden");
  $("sim-loading").classList.remove("hidden");
  showError("");
  try {
    const data = await apiJson(`/similar?subjectId=${encodeURIComponent(subjectId)}&mode=${encodeURIComponent(state.simMode)}&topK=16&feedbackSource=web`);
    const q = data.query;
    $("sim-query-card").innerHTML = `
      <div class="card-top">
        ${renderCover(q, null)}
        <div class="card-body">
          <div class="card-title-row">
            <h3 style="margin:0;">查询作品：${esc(q.title)}</h3>
            <span class="score-badge">★ ${q.score ? q.score.toFixed(1) : "—"}</span>
          </div>
          <div class="card-meta">
            <span>Bangumi ID ${q.subjectId}</span>
            <span>${esc(q.date || "")}</span>
            <span>${esc(q.studio || "")}</span>
            <span>训练交互数：${q.trainedInteractions}</span>
            ${q.isZeroShotBridge ? `<span class="tag-pill blue">零样本内容桥查询</span>` : `<span class="tag-pill green">协同暖作品</span>`}
            <span>检索耗时 ${data.meta.latency_ms} ms</span>
          </div>
          <div class="card-badges">${(q.tags || []).map((t) => `<span class="tag-pill">${esc(t)}</span>`).join("")}</div>
        </div>
      </div>`;
    $("sim-query-card").classList.remove("hidden");
    const grid = $("sim-results-grid");
    grid.innerHTML = data.items.map((c, i) => renderAnimeCard(c, i + 1)).join("");
    grid.classList.remove("hidden");
    bindCardInteractions(grid);
  } catch (err) {
    showError(err.message);
  } finally {
    $("sim-loading").classList.add("hidden");
  }
}

let searchTimer = null;
function initSimilarSearch() {
  const input = $("sim-search-input");
  const dd = $("sim-search-dropdown");
  input.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const q = input.value.trim();
    if (!q) {
      dd.classList.add("hidden");
      return;
    }
    searchTimer = setTimeout(async () => {
      try {
        const res = await apiJson(`/catalog/search?q=${encodeURIComponent(q)}&limit=10`);
        if (!res.items.length) {
          dd.innerHTML = `<div class="search-item muted">未找到匹配的非 NSFW 动画</div>`;
        } else {
          dd.innerHTML = res.items
            .map(
              (it) => `
              <div class="search-item" data-pick-sid="${it.subjectId}">
                <div>
                  <strong>${esc(it.title)}</strong>
                  <span class="muted" style="margin-left:6px;">${esc(it.date || "")} · ★ ${it.score ? it.score.toFixed(1) : "—"}</span>
                </div>
                <div>${it.isZeroShotBridge ? `<span class="tag-pill blue">零样本桥</span>` : `<span class="tag-pill">ID ${it.subjectId}</span>`}</div>
              </div>`
            )
            .join("");
          dd.querySelectorAll("[data-pick-sid]").forEach((el) => {
            el.addEventListener("click", () => {
              input.value = el.querySelector("strong").textContent;
              loadSimilarAnime(Number(el.dataset.pickSid));
            });
          });
        }
        dd.classList.remove("hidden");
      } catch {
        dd.classList.add("hidden");
      }
    }, 220);
  });

  $("sim-mode-pills").querySelectorAll("[data-sim-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.simMode = btn.dataset.simMode;
      $("sim-mode-pills").querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.simSubjectId) loadSimilarAnime(state.simSubjectId);
    });
  });

  document.querySelectorAll("[data-sim-id]").forEach((btn) => {
    btn.addEventListener("click", () => loadSimilarAnime(Number(btn.dataset.simId)));
  });
}

function renderStatusCards(st) {
  const grid = $("status-cards-grid");
  if (!st) return;
  const ds = st.model?.datasetSummary || {};
  const val = st.model?.validationMetrics || {};
  const ac = st.asyncCompatibility || {};
  const col = st.collector || {};
  const cards = [
    {
      title: "活跃模型版本",
      val: st.model?.modelVersion || "—",
      sub: `格式 ${st.model?.packFormat || "—"} · ${st.model?.quantization || "fp16"} · 门禁 ${st.model?.qualityGatePassed ? "通过 ✓" : "未通过"}`,
    },
    {
      title: "训练数据集规模",
      val: `${(ds.n_users || 20047).toLocaleString()} 匿名用户`,
      sub: `版本 ${st.model?.datasetVersion || "—"} · ${(ds.mapped_non_nsfw_rows || 0).toLocaleString()} 非 NSFW 交互 · 近两年新番覆盖 ${((ds.recent_2y_item_coverage || 1) * 100).toFixed(1)}%`,
    },
    {
      title: "现网目录与语义底座",
      val: `${(st.catalog?.nonNsfwAnime || 0).toLocaleString()} / ${(st.catalog?.totalAnime || 0).toLocaleString()} 部`,
      sub: `vectorVersion ${st.catalog?.vectorVersion || "—"} · ${st.catalog?.archiveRevision || ""}`,
    },
    {
      title: "异步目录零样本桥",
      val: `${(ac.zero_shot_bridged_items || 0).toLocaleString()} 部零样本托管`,
      sub: `${ac.exact_catalog_match ? "与训练目录同版" : "已跨版热对齐"} · 已映射活跃协同作品 ${(ac.trained_active_items_mapped || 0).toLocaleString()} 部`,
    },
    {
      title: "CPU 节点实际资源消耗",
      val: `${st.processRssMb || st.engineArrayRamMb || 0} MB RSS`,
      sub: `磁盘模型包 ${st.packDiskMb || 0} MB · 冷加载 ${st.loadTimeSec || 0}s · Pareto 实测 p50 ${val.pareto_cold_cpu_p50_ms || "21"} ms`,
    },
    {
      title: "数据增量维护与对账",
      val: col.validUsersTotal ? `${col.validUsersTotal.toLocaleString()} 用户池` : "海外周期维护中",
      sub: col.updatedAtUtc
        ? `最近增量 ${col.lastIncrementalCrawlUtc || "—"} · 已对账 ${col.fullReconciledUsers || 0} 人 · 边界审计 ${col.boundaryAuditPassed ? "通过 ✓" : "待查"}`
        : "海外节点周期增量拉取 + 60 天滚动完整对账",
    },
    {
      title: "服务运行健康与热更新",
      val: `已服务 ${(st.requestsServed || 0).toLocaleString()} 次推理`,
      sub: `运行时长 ${Math.round((st.uptimeSec || 0) / 60)} 分钟 · 热加载次数 ${st.reloadCount || 1} · 最近加载 ${st.lastReloadUtc || "—"}`,
    },
    {
      title: "可回退模型版本",
      val: `${(st.installedModels || []).length} 个已验证版本`,
      sub: (st.installedModels || [])
        .map((m) => `${m.modelVersion}${m.isCurrent ? " (当前)" : m.isRollbackTarget ? " (回退点)" : ""}`)
        .join(" · ") || "—",
    },
  ];
  grid.innerHTML = cards
    .map(
      (c) => `
      <div class="stat-box">
        <div class="stat-box-title">${esc(c.title)}</div>
        <div class="stat-box-val">${esc(c.val)}</div>
        <div class="stat-box-sub">${esc(c.sub)}</div>
      </div>`
    )
    .join("");
}

async function loadLiveStatus() {
  const dot = $("live-status-dot");
  const txt = $("live-status-text");
  dot.className = "status-dot loading";
  try {
    const st = await apiJson("/status");
    state.statusData = st;
    dot.className = "status-dot ok";
    txt.textContent = `在线 · ${st.model?.modelVersion || "Core 3.0"} · ${st.processRssMb || st.engineArrayRamMb} MB`;
    $("header-version-pill").textContent = st.model?.modelVersion || "v3.0.0";
    if (st.catalog?.totalAnime) $("kpi-catalog").textContent = st.catalog.totalAnime.toLocaleString();
    const ds = st.model?.datasetSummary;
    if (ds?.n_users) {
      $("kpi-dataset-sub").textContent = `${ds.n_users.toLocaleString()} 匿名用户 · ${(ds.mapped_non_nsfw_rows / 1e6).toFixed(2)}M 交互`;
    }
    if (st.model?.validationMetrics?.pareto_cold_cpu_p50_ms) {
      $("kpi-latency").textContent = `${st.model.validationMetrics.pareto_cold_cpu_p50_ms} ms`;
    }
    renderStatusCards(st);
    if (st.feedbackStats) renderScoreboard(st.feedbackStats);
  } catch (err) {
    dot.className = "status-dot err";
    txt.textContent = "推理节点离线或不可达";
    console.warn("Status load failed:", err);
  }
}

async function loadPresets() {
  const row = $("preset-row");
  try {
    const res = await apiJson("/presets");
    (res.presets || []).forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      btn.textContent = p.label;
      btn.title = p.description;
      btn.addEventListener("click", () => {
        $("bgm-username").value = "";
        row.querySelectorAll(".chip-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.activeTab === "blind") {
          state.lastPayload = { presetId: p.id };
          startBlindTest();
        } else {
          runCompare({ presetId: p.id });
        }
      });
      row.appendChild(btn);
    });
  } catch {
    // fallback if offline
  }
}

function switchTab(tabId) {
  if (tabId === "blind") loadScoreboard();
  state.activeTab = tabId;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tabId}`));
  const showUserBar = tabId === "lab" || tabId === "blind";
  $("user-query-panel").classList.toggle("hidden", !showUserBar);
}

function init() {
  renderBenchmarkTables();
  renderAlgoPills();
  initSimilarSearch();

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("user-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const u = $("bgm-username").value.trim();
    if (!u) {
      showError("请输入 Bangumi 用户名或数字 ID，或点击下方示例画像体验。");
      return;
    }
    $("preset-row").querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
    if (state.activeTab === "blind") {
      state.lastPayload = { username: u };
      startBlindTest();
    } else {
      runCompare({ username: u });
    }
  });

  $("toggle-compare-mode").addEventListener("change", (e) => {
    state.compareMode = e.target.checked;
    $("compare-right-algo").classList.toggle("hidden", !state.compareMode);
    renderLabResults();
  });

  $("compare-right-algo").addEventListener("change", (e) => {
    state.compareRightAlgo = e.target.value;
    renderLabResults();
  });

  $("feedback-source").addEventListener("change", () => renderScoreboard());
  $("btn-start-blind").addEventListener("click", startBlindTest);
  $("blind-vote-bar").querySelectorAll("[data-blind-vote]").forEach((btn) => {
    btn.addEventListener("click", () => submitBlindVote(btn.dataset.blindVote));
  });
  $("btn-refresh-status").addEventListener("click", loadLiveStatus);

  loadLiveStatus();
  loadPresets();
}

init();
