const { test } = require("node:test");
const assert = require("node:assert/strict");
const Photos = require("./web/photos.js");
const raw = { width: 500, height: 300 };
const car = {
  id: 10,
  label: "car",
  confidence: 0.91,
  box: [50.8, 40.2, 120.1, 130],
};
const truck = {
  id: 21,
  label: "truck",
  confidence: 0.85,
  box: [123, 10, 386, 284],
};
test("crop only source pixels inside outward-rounded, bounded rectangle", () => {
  assert.deepEqual(Photos.bounds(car, 500, 300), [50, 40, 71, 90]);
  assert.deepEqual(
    Photos.bounds({ box: [-3, 10, 510, 320] }, 500, 300),
    [0, 10, 500, 290],
  );
  for (const box of [
    [34, 4, 22, 15],
    [1, 2, 1, 3],
    [555, 0, 670, 300],
    [1, 2, NaN, 5],
  ]) {
    assert.equal(Photos.bounds({ box }, 500, 300), null);
  }
});
test("two moving thumbnails use their own raw frames and correct crop geometry", () => {
  const calls = [];
  const canvas = {
    getContext: () => ({ drawImage: (...args) => calls.push(args) }),
  };
  Photos.draw(canvas, raw, car);
  const second = { ...raw };
  Photos.draw(canvas, second, truck, true);
  assert.equal(calls[0][0], raw);
  assert.equal(calls[1][0], second);
  assert.deepEqual(calls[0].slice(1, 5), [50, 40, 71, 90]);
  assert.deepEqual(calls[1].slice(1), [123, 10, 263, 274, 0, 0, 263, 274]);
});
test("current counts include every class even before ID assignment", () => {
  const rows = [
    car,
    truck,
    { ...car, id: 55 },
    { ...car, id: null, label: "dog" },
  ];
  assert.deepEqual(Object.fromEntries(Photos.counts(rows)), {
    car: 2,
    truck: 1,
    dog: 1,
  });
  assert.equal(Photos.counts([]).size, 0);
});
test("gallery preserves best frame, counts a persistent ID once and skips pending IDs", () => {
  const log = new Map();
  Photos.remember(log, raw, [car, truck, { ...car, id: null }], 5);
  Photos.remember(log, raw, [{ ...car, box: [0, 0, 84, 90] }], 6);
  assert.equal(log.size, 2);
  assert.equal(log.get(10).index, 5);
  const closer = { ...car, box: [20, 20, 241, 180] };
  Photos.remember(log, raw, [closer], 12);
  assert.equal(log.get(10).row, closer);
  assert.equal(log.get(10).index, 12);
  assert.equal(log.get(21).index, 5);
  assert.deepEqual(
    Object.fromEntries(Photos.counts([...log.values()].map((v) => v.row))),
    { car: 1, truck: 1 },
  );
});
test("temporary conflicting labels do not change a stable ID's count or pixels", () => {
  const memory = new Map();
  const prediction = { ...truck, id: car.id, confidence: 0.23 };
  for (let i = 0; i < 5; i++) Photos.stabilize(memory, [car], i);
  const [display] = Photos.stabilize(memory, [prediction], 5);
  assert.equal(display.label, "car");
  assert.equal(display.rawLabel, "truck");
  assert.equal(display.confidence, 0.23);
  assert.deepEqual(display.box, prediction.box);
  assert.equal(prediction.label, "truck");
  assert.equal(Photos.stabilize(memory, [prediction], 10)[0].label, "checking");
  assert.equal(
    Photos.stabilize(memory, [{ ...car, id: null }], 11)[0].label,
    "checking",
  );
});
test("weak class switches stay under checking until the same car has support", () => {
  const memory = new Map(),
    log = new Map();
  const labels = [
    ["airplane", 0.374],
    ["truck", 0.357],
    ["truck", 0.232],
    ["car", 0.442],
    ["truck", 0.423],
    ["airplane", 0.182],
    ["truck", 0.478],
    ["car", 0.5],
    ["boat", 0.589],
    ["car", 0.6],
    ["car", 0.7],
    ["car", 0.6],
    ["car", 0.8],
  ];
  for (const [index, [label, confidence]] of labels.entries()) {
    const [o] = Photos.stabilize(
      memory,
      [{ ...car, label, confidence }],
      index,
    );
    assert.ok(["checking", "car"].includes(o.label));
    Photos.remember(log, raw, [o], index);
  }
  assert.equal(log.size, 1);
  assert.equal(log.get(car.id).row.label, "car");
});
