"""Versioned serving experiment. No profile, cursor or history stored server-side."""
from datetime import date, datetime, timezone
from random import SystemRandom

POLICY = "pareto-mix-v1"


def mix(catalog, history, eligible, pareto, blended, content, slots, batch, now, select_pareto, rng=None):
    rng = rng or SystemRandom()
    # Rank a bounded prefix. The random arm independently scans every valid entry.
    start = batch * 24
    full = catalog.collapse_and_filter_scores(blended, history, top_k=max(48, start + 24),
                                               allowed_item_mask=eligible)
    used_series = {catalog.idx_to_series[i] for i in pareto}
    used_fp = {catalog.fingerprints[i] for i in pareto}
    ranked = list(pareto) + [i for i, _ in full if catalog.idx_to_series[i] not in used_series
                             and catalog.fingerprints[i] not in used_fp]
    window = ranked[start:start + 24]
    if batch:
        # Reuse the original quota and MMR selector within each disjoint deeper window.
        scores = dict(full)
        selected = select_pareto([(i, scores[i]) for i in window])
        window = selected + [i for i in window if i not in selected]
    head, edge = window[:18], window[18:]
    used_series.update(catalog.entered_series_keys(history))
    used_series.update(catalog.idx_to_series[i] for i in ranked[:start + 24])
    used_fp.update(catalog.fingerprints[i] for i in ranked[:start + 24])
    candidates = eligible & catalog.is_valid_entry & catalog.non_nsfw_mask & (blended <= 0) & (content <= 0)
    for i, _, _ in history:
        if 0 <= i < catalog.n_items:
            candidates[i] = False
    outside = [i for i in candidates.nonzero()[0].tolist()
               if catalog.idx_to_series[i] not in used_series and catalog.fingerprints[i] not in used_fp]
    if not head:
        return [], {}
    result, contexts = [], {}
    today = datetime.fromtimestamp(now, timezone.utc).date()
    for pos in range(1, 21):
        if pos == 4 and edge:
            kind, origin, pool = "edge", "window", edge
        elif pos == 8 and outside:
            kind, origin, pool = "outside", "catalog", outside
        elif head:
            kind, origin, pool = "match", "deep_pareto" if batch else "pareto", head
        elif edge:
            kind, origin, pool = "edge", "window", edge
        else:
            break
        size = 1 if kind == "match" else len(pool)
        i = pool.pop(0 if size == 1 else rng.randrange(size))
        if kind != "match":
            slots[i] = kind
        try:
            age = (today - date.fromisoformat(catalog.dates[i])).days
            recent = int(0 <= age < 90)
        except (ValueError, TypeError):
            recent = -1
        result.append(i)
        contexts[i] = [POLICY, pos, origin, kind, 1 / size, round(float(blended[i]), 4),
                       round(float(content[i]), 4), int(catalog.rating_totals[i] < 2000), recent]
    return result, contexts
