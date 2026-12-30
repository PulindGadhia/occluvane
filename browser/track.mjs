// Two browser-native baselines. The Python build keeps the original trackers.
export function overlap(a, b) {
  const i =
    Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return (
    i /
    Math.max(
      1,
      (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i,
    )
  );
}
export class Tracker {
  constructor(mode) {
    this.motion = mode === "Motion";
    this.items = [];
    this.id = 0;
  }
  step(input) {
    const rows = input.map((o) => ({ ...o, id: null }));
    const candidates = [];
    for (const t of this.items) {
      t.age++;
      const pred = t.box.map((v, k) => v + t.v[k % 2] * Math.min(t.age, 6));
      for (const o of rows) {
        if (o.label !== t.label) continue;
        const score = this.motion
          ? Math.max(overlap(pred, o.box), overlap(t.box, o.box) * 0.85)
          : overlap(t.box, o.box);
        if (score > (this.motion ? 0.14 : 0.32))
          candidates.push({ o, t, score: score / (1 + 0.08 * t.age) });
      }
    }
    candidates.sort(
      (a, b) =>
        Number(b.o.confidence >= 0.3) - Number(a.o.confidence >= 0.3) ||
        b.score - a.score,
    );
    for (const { o, t } of candidates) {
      if (o.id || !t.age) continue;
      o.id = t.id;
      t.v = t.v.map(
        (v, i) =>
          0.4 * v +
          (0.6 * (o.box[i] + o.box[i + 2] - (t.box[i] + t.box[i + 2]))) /
            (2 * t.age),
      );
      t.box = o.box;
      t.age = 0;
    }
    this.items = this.items.filter((t) => t.age < (this.motion ? 18 : 2));
    for (const o of rows)
      if (!o.id && o.confidence >= 0.3) {
        o.id = ++this.id;
        this.items.push({ ...o, v: [0, 0], age: 0 });
      }
    return rows.filter((o) => o.id);
  }
}
export function score(tracks, cfg, end) {
  const keys = Object.keys(cfg.anchors)
    .map(Number)
    .sort((a, b) => a - b);
  function at(i) {
    const a = keys.filter((n) => n <= i).at(-1) ?? keys[0],
      b = keys.find((n) => n >= i) ?? a;
    const [x, y] = cfg.anchors[a].map(
      (v, j) =>
        (v + ((cfg.anchors[b][j] - v) * (i - a)) / (b - a || 1)) *
        (j ? cfg.height : cfg.width),
    );
    const hits = tracks[i].filter(
      ({ box: [l, t, r, b] }) => l <= x && x <= r && t <= y && y <= b,
    );
    return hits.length > 1 ? "ambiguous" : (hits[0]?.id ?? null);
  }
  const before = at(cfg.start - 1),
    observations = Array.from({ length: Math.round(cfg.fps) }, (_, k) =>
      at(end + k),
    );
  const found =
    typeof before === "number"
      ? observations.findIndex(
          (v, i) =>
            v === before &&
            observations[i + 1] === v &&
            observations[i + 2] === v,
        )
      : -1;
  return {
    before,
    observations,
    status:
      typeof before !== "number"
        ? "unscorable"
        : found >= 0
          ? "recovered"
          : observations.includes("ambiguous")
            ? "ambiguous"
            : observations.some((v) => v && v !== before)
              ? "changed"
              : observations.some(Boolean)
                ? "unstable"
                : "missing",
    ms: found < 0 ? null : Math.round((found * 1000) / cfg.fps),
    frame: found < 0 ? null : end + found,
  };
}
// Convert class-first xywh exports to the same sorted xyxy rows as end-to-end exports.
export function decode({ dims, data }, classes) {
  const [batch, channels, count] = dims;
  if (batch !== 1 || dims.length !== 3) throw Error("Unexpected model shape.");
  if (count === 6 && channels !== classes + 4) {
    for (let i = 4; i < data.length; i += 6)
      if (!(data[i] >= 0 && data[i] <= 1)) throw Error("Invalid confidence.");
    return data;
  }
  if (channels !== classes + 4)
    throw Error("Model and label set do not match.");
  const candidates = [];
  for (let a = 0; a < count; a++) {
    let best = 0.14,
      id = -1;
    for (let k = 0; k < classes; k++) {
      const strength = data[(4 + k) * count + a];
      if (strength > best && strength <= 1) {
        best = strength;
        id = k;
      }
    }
    if (id < 0) continue;
    const x = data[a],
      y = data[a + count],
      w = data[a + 2 * count] / 2,
      h = data[a + 3 * count] / 2;
    candidates.push([x - w, y - h, x + w, y + h, best, id]);
  }
  return candidates.sort((a, b) => b[4] - a[4]).flat();
}

// Share scaling, confidence filtering and overlap suppression with the build-time preview.
export function detectionRows(tensor, labels, w, h, scale, dx, dy) {
  const out = decode(tensor, labels.length),
    rows = [];
  for (let i = 0; i < out.length; i += 6) {
    if (out[i + 4] < 0.14) continue;
    const label = labels[Math.round(out[i + 5])];
    const box = [0, 1, 2, 3].map((k) =>
      Math.max(
        0,
        Math.min(k % 2 ? h : w, (out[i + k] - (k % 2 ? dy : dx)) / scale),
      ),
    );
    if (
      !label ||
      box[2] - box[0] < 3 ||
      box[3] - box[1] < 4 ||
      rows.some((o) => o.label === label && overlap(o.box, box) > 0.48)
    )
      continue;
    rows.push({ label, confidence: Math.round(1000 * out[i + 4]) / 1000, box });
  }
  return rows;
}
