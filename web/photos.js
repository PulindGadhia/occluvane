// All coordinates refer to the decoded source, before the display overlay.
"use strict";
const Photos = (() => {
  function bounds(row, width, height) {
    const [l, t, r, b] = row.box;
    if (![l, t, r, b].every(Number.isFinite) || r <= l || b <= t) return null;
    const x = Math.max(0, Math.floor(l)),
      y = Math.max(0, Math.floor(t));
    const w = Math.min(width, Math.ceil(r)) - x,
      h = Math.min(height, Math.ceil(b)) - y;
    return w > 0 && h > 0 ? [x, y, w, h] : null;
  }

  function draw(canvas, raw, row, original = false) {
    const rect = bounds(row, raw.width, raw.height);
    if (!rect) return false;
    const [x, y, w, h] = rect;
    const scale = original ? 1 : Math.min(152 / w, 108 / h);
    const dw = Math.max(1, Math.round(w * scale)),
      dh = Math.max(1, Math.round(h * scale));
    if (canvas.width !== dw) canvas.width = dw;
    if (canvas.height !== dh) canvas.height = dh;
    const g = canvas.getContext("2d");
    g.drawImage(raw, x, y, w, h, 0, 0, dw, dh);
    return true;
  }

  // Only change the displayed class. Keep the exact box, ID, detector label
  // and score from each frame so the photo is independently inspectable.
  function stabilize(memory, rows, index) {
    for (const [id, state] of memory)
      if (index - state.last > 3) memory.delete(id);
    return rows.map((row) => {
      const rawLabel = row.label;
      if (row.id == null) return { ...row, rawLabel, label: "checking" };
      const state = memory.get(row.id) ?? { votes: [], label: "checking" };
      state.last = index;
      state.votes.push(row);
      if (state.votes.length > 8) state.votes.shift();
      memory.set(row.id, state);
      let total = 0;
      const votes = new Map();
      for (const v of state.votes) {
        total += v.confidence;
        votes.set(v.label, (votes.get(v.label) || 0) + v.confidence);
      }
      for (const [label, weight] of votes) {
        const strong = label === rawLabel && row.confidence >= 0.65;
        if ((weight >= 1.2 || strong) && weight >= 0.6 * total)
          state.label = label;
      }
      if (!votes.has(state.label)) state.label = "checking";
      return { ...row, rawLabel, label: state.label };
    });
  }

  function counts(rows) {
    const result = new Map();
    for (const o of rows) result.set(o.label, (result.get(o.label) || 0) + 1);
    return result;
  }

  // Preserve a large, confident view of each ID. Penalize clipped boxes.
  // Each entry refers to exactly one source frame and one detector output.
  function remember(log, raw, rows, index) {
    const changes = [];
    for (const row of rows) {
      if (row.id == null) continue;
      const rect = bounds(row, raw.width, raw.height);
      if (!rect) continue;
      const [x, y, w, h] = rect;
      const clipped =
        x <= 1 || y <= 1 || x + w >= raw.width - 1 || y + h >= raw.height - 1;
      const score =
        row.confidence ** 2 * Math.sqrt(w * h) * (clipped ? 0.35 : 1);
      const old = log.get(row.id);
      if (
        old &&
        old.row.label === row.label &&
        (old.score >= score ||
          (row.rawLabel &&
            row.label !== "checking" &&
            row.rawLabel !== row.label))
      )
        continue;
      const record = { row, index, score };
      log.set(row.id, record);
      changes.push(record);
    }
    return changes;
  }
  return { bounds, draw, counts, remember, stabilize };
})();
if (typeof module !== "undefined") module.exports = Photos;
