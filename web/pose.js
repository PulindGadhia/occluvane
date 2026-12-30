"use strict";
// Compact COCO WholeBody layout: body 0–16, feet 17–22, hands 23–43 and 44–64.
const BodyPose = (() => {
  const LEFT = "#37f0ed",
    RIGHT = "#ffbd45",
    CENTER = "#f7fbff";
  const bones = [
    [5, 6, CENTER],
    [11, 12, CENTER],
    [5, 7, LEFT],
    [7, 9, LEFT],
    [5, 11, LEFT],
    [11, 13, LEFT],
    [13, 15, LEFT],
    [6, 8, RIGHT],
    [8, 10, RIGHT],
    [6, 12, RIGHT],
    [12, 14, RIGHT],
    [14, 16, RIGHT],
  ];
  const feet = [
    [15, 17, LEFT],
    [15, 18, LEFT],
    [15, 19, LEFT],
    [16, 20, RIGHT],
    [16, 21, RIGHT],
    [16, 22, RIGHT],
  ];
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const span = (o) => Math.max(o.box[3] - o.box[1], o.box[2] - o.box[0]);
  function waving(path, extent) {
    const threshold = extent * 0.065;
    let extreme = path[0],
      direction = 0,
      turns = 0;
    for (const point of path) {
      const delta = point - extreme;
      if (!direction && Math.abs(delta) > threshold)
        direction = Math.sign(delta);
      if (direction * delta < -threshold) {
        turns++;
        direction = -direction;
      }
      if (direction * delta > 0) extreme = point;
    }
    return turns >= 2;
  }
  function update(memory, rows, index) {
    for (const [key, old] of memory)
      if (index - old.last > 1) memory.delete(key);
    for (const o of rows) {
      if (!o.pose) continue;
      const size = span(o);
      let old = o.id == null ? null : memory.get(o.id);
      if (
        old &&
        (old.last !== index - 1 || distance(old.origin, o.box) > size * 0.42)
      )
        old = null;
      const points = o.pose.map((p, i) => {
        const before = old?.points[i];
        if (!p || !before) return p;
        const motion = distance(before, p) / size;
        // Slow motion benefits from smoothing. Fast movements stay responsive.
        const weight = Math.min(1, 0.55 + motion * 7);
        return p.map((n, j) => before[j] + weight * (n - before[j]));
      });
      const next = {
        points,
        origin: o.box,
        last: index,
        paths: [],
        raised: [],
      };
      const up = [],
        waves = [];
      for (const side of [0, 1]) {
        const hand = points[9 + side],
          shoulder = points[5 + side];
        const previous = old?.paths[side] || [];
        const connected =
          hand &&
          previous.length &&
          distance(hand, previous.at(-1)) < 0.34 * size;
        next.paths[side] = hand
          ? [...(connected ? previous.slice(-13) : []), hand]
          : [];
        const raised = hand && shoulder && hand[1] < shoulder[1] - 0.05 * size;
        next.raised[side] = raised
          ? [
              ...(connected ? old.raised[side].slice(-21) : []),
              hand[0] - shoulder[0],
            ]
          : [];
        if (next.raised[side].length >= 2) up.push(side);
        if (waving(next.raised[side], size)) waves.push(side);
      }
      if (waves.length) o.gesture = "Waving";
      else if (up.length === 2) o.gesture = "Both hands up";
      else if (up.length === 1)
        o.gesture = up[0] === 0 ? "Left hand up" : "Right hand up";
      o.pose = points;
      if (o.id != null) memory.set(o.id, next);
    }
  }
  function draw(ctx, o, history, trails) {
    const p = o.pose;
    if (!p) return;
    const size = span(o),
      k = Math.max(1, ctx.canvas.width / 1000);
    const radius = Math.min(4.4 * k, Math.max(1.9 * k, size * 0.012));
    const width = Math.max(1.3 * k, radius * 0.76);
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    function stroke(a, b, color, w) {
      if (!a || !b) return;
      ctx.beginPath();
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.strokeStyle = "rgba(3,14,37,.75)";
      ctx.lineWidth = w + Math.max(1, w * 0.7);
      ctx.stroke();
      ctx.strokeStyle = color;
      ctx.lineWidth = w;
      ctx.stroke();
    }
    function dot(a, color, r) {
      if (!a) return;
      ctx.beginPath();
      ctx.arc(...a, r, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = Math.max(0.8, r * 0.35);
      ctx.strokeStyle = "#08172d";
      ctx.stroke();
    }
    for (const side of [0, 1]) {
      const path = history?.paths[side] || [];
      if (trails && p[9 + side]) {
        for (let j = 1; j < path.length; j++) {
          ctx.globalAlpha = (0.65 * j) / path.length;
          stroke(
            path[j - 1],
            path[j],
            side ? RIGHT : LEFT,
            (width * j) / path.length,
          );
        }
        ctx.globalAlpha = 1;
      }
    }
    for (const [a, b, color] of bones) stroke(p[a], p[b], color, width);
    if (p[5] && p[6]) {
      const neck = [(p[5][0] + p[6][0]) / 2, (p[5][1] + p[6][1]) / 2];
      stroke(neck, p[0], CENTER, width * 0.78);
      dot(neck, CENTER, radius * 0.7);
    }
    if (size > 145) {
      for (const [a, b, color] of feet) stroke(p[a], p[b], color, width * 0.68);
      for (let j = 17; j < 23; j++)
        dot(p[j], j < 20 ? LEFT : RIGHT, radius * 0.68);
      for (const [wrist, root, color] of [
        [9, 23, LEFT],
        [10, 44, RIGHT],
      ]) {
        if (!p[wrist] || !p[root]) continue;
        stroke(p[wrist], p[root], color, width * 0.65);
        for (let i = 1; i <= 20; i++) {
          const prev = (i - 1) % 4 === 0 ? root : root + i - 1;
          stroke(p[prev], p[root + i], color, width * 0.55);
        }
        for (let i = 0; i <= 20; i++)
          dot(p[root + i], i % 4 ? color : CENTER, radius * 0.47);
      }
    }
    for (let j = 5; j <= 16; j++) dot(p[j], j % 2 ? LEFT : RIGHT, radius);
    dot(p[0], CENTER, radius);
    ctx.restore();
  }
  const names = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_big_toe",
    "left_small_toe",
    "left_heel",
    "right_big_toe",
    "right_small_toe",
    "right_heel",
  ];
  for (const side of ["left", "right"]) {
    names.push(side + "_palm");
    for (const digit of ["thumb", "index", "middle", "ring", "little"])
      for (let i = 1; i <= 4; i++) names.push(side + "_" + digit + "_" + i);
  }

  function motionFrame(rows, frame, timeSeconds) {
    const people = rows
      .filter((o) => o.pose)
      .map((o) => ({
        id: o.id ?? null,
        gesture: o.gesture ?? null,
        points: o.pose.map((p) => p && p.map((n) => Math.round(n * 10) / 10)),
      }));
    return people.length ? { frame, timeSeconds, people } : null;
  }
  function motionBlob(video, frames) {
    const data = {
      video: video.name,
      width: video.width,
      height: video.height,
      fps: video.fps ?? null,
      coordinates:
        "[x,y] pixels from top left. Null for unavailable landmarks.",
      timeline: video.fps
        ? "Source frames and nominal video time"
        : "Analyzed frames and elapsed seconds from recording start",
      names,
      frames,
    };
    return new Blob([JSON.stringify(data)], { type: "application/json" });
  }
  return { update, draw, motionFrame, motionBlob };
})();
if (typeof module !== "undefined") module.exports = BodyPose;
