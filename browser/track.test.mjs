import { test } from "node:test";
import assert from "node:assert/strict";
import { Tracker, decode, score } from "./track.mjs";
const car = (x, id) => ({
  label: "car",
  confidence: 0.9,
  box: [x, 10, x + 40, 50],
  id,
});
test("YOLO channel-first output is decoded before thresholding", () => {
  const data = [20, 30, 15, 30, 10, 20, 10, 16, 0.1, 0.75, 0.89, 0.25];
  assert.deepEqual(
    decode({ dims: [1, 6, 2], data }, 2),
    [15, 10, 25, 20, 0.89, 1, 20, 22, 40, 38, 0.75, 0],
  );
  assert.throws(() =>
    decode({ dims: [1, 1, 6], data: [1, 2, 3, 4, 300, 2] }, 80),
  );
});
test("motion prediction bridges a short gap while overlap expires", () => {
  for (const mode of ["Motion", "Overlap"]) {
    const tr = new Tracker(mode);
    tr.step([car(0)]);
    tr.step([car(3)]);
    tr.step([]);
    tr.step([]);
    assert.equal(tr.step([car(12)])[0].id, mode === "Motion" ? 1 : 2);
  }
});
test("nearby detections keep separate IDs even when detector order changes", () => {
  const t = new Tracker("Motion");
  t.step([car(0), car(70)]);
  assert.deepEqual(
    t.step([car(68), car(3)]).map((x) => x.id),
    [2, 1],
  );
  assert.equal(t.step([{ ...car(3), label: "person" }])[0].id, 3);
});
test("recovery requires the original ID on three successive frames", () => {
  const cfg = {
    start: 1,
    width: 100,
    height: 100,
    fps: 5,
    anchors: { 0: [0.2, 0.2], 6: [0.2, 0.2] },
  };
  const rows = [1, 0, 0, 2, 1, 1, 1].map((i) => (i ? [car(0, i)] : []));
  assert.equal(score(rows, cfg, 2).ms, 400);
  rows[5] = [car(1, 1), car(3, 2)];
  assert.equal(score(rows, cfg, 2).status, "ambiguous");
  rows[0] = [];
  assert.equal(score(rows, cfg, 2).status, "unscorable");
});
