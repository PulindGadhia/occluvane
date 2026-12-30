const test = require("node:test");
const assert = require("node:assert/strict");
const BodyPose = require("./web/pose.js");

function person(id, leftX = 100, rightUp = false) {
  const pose = Array(65).fill(null);
  pose[5] = [110, 100];
  pose[6] = [65, 100];
  pose[7] = [140, 110];
  pose[9] = [leftX, 60];
  pose[10] = [45, rightUp ? 60 : 140];
  return { id, pose, box: [10, 10, 190, 210] };
}

test("waving and raised wrists are independent per tracker ID", () => {
  const memory = new Map();
  let rows;
  [100, 132, 98, 134].forEach((x, i) => {
    rows = [person(1, x), person(2, 110, true), person(3)];
    BodyPose.update(memory, rows, i);
    if (i === 0) assert.equal(rows[0].gesture, undefined);
  });
  assert.deepEqual(
    rows.map((o) => o.gesture),
    ["Waving", "Both hands up", "Left hand up"],
  );
  assert.equal(memory.get(1).paths[0].length, 4);
});
test("occlusion, missed frames and large jumps break wrist trails", () => {
  const memory = new Map();
  BodyPose.update(memory, [person(1)], 0);
  const hidden = person(1);
  hidden.pose[9] = null;
  BodyPose.update(memory, [hidden], 1);
  assert.equal(hidden.pose[9], null);
  assert.deepEqual(memory.get(1).paths[0], []);
  for (const i of [2, 6, 7]) {
    const o = person(1);
    if (i === 7) o.box[0] += 100;
    BodyPose.update(memory, [o], i);
    assert.equal(o.gesture, undefined);
    assert.equal(memory.get(1).paths[0].length, 1);
  }
  BodyPose.update(memory, [person(null)], 10);
  assert.equal(memory.size, 0);
});
test("no wave when the entire body shifts, and trails stay bounded", () => {
  const memory = new Map();
  for (let i = 0; i < 55; i++) {
    const o = person(5);
    for (const p of o.pose) if (p) p[0] += (i % 2) * 40;
    BodyPose.update(memory, [o], i);
    assert.notEqual(o.gesture, "Waving");
  }
  assert.equal(memory.get(5).paths[0].length, 14);
});
test("canvas draws real finger links and skips missing landmarks", () => {
  const o = person(1);
  o.pose[23] = [100, 59];
  o.pose[24] = [102, 56];
  o.pose[25] = [105, 55];
  const lines = [],
    dots = [];
  const ctx = {
    canvas: { width: 768 },
    save() {},
    restore() {},
    beginPath() {},
    moveTo() {},
    stroke() {},
    fill() {},
    lineTo(...args) {
      lines.push(args);
    },
    arc(x, y) {
      dots.push([x, y]);
    },
  };
  BodyPose.draw(ctx, o, null, true);
  assert.ok(lines.some((p) => p[0] === 105 && p[1] === 55));
  assert.ok(dots.some((p) => p[0] === 102 && p[1] === 56));
  assert.ok([...dots, ...lines].every((p) => p.every(Number.isFinite)));
  o.pose[24] = null;
  lines.length = 0;
  BodyPose.draw(ctx, o, null, true);
  assert.ok(!lines.some((p) => p[0] === 105 && p[1] === 55));
});
test("motion exports keep source timing or recording time and contain only tracked points", async () => {
  const rows = [person(6), { id: 7, label: "car", box: [1, 2, 3, 4] }];
  const motion = BodyPose.motionFrame(rows, 42, 1.52);
  assert.equal(BodyPose.motionFrame(rows.slice(1), 43, 1.6), null);
  for (const fps of [undefined, 25]) {
    const data = JSON.parse(
      await BodyPose.motionBlob(
        { name: "Sample", width: 800, height: 600, fps },
        [motion],
      ).text(),
    );
    assert.equal(data.names.length, 65);
    assert.equal(data.names[9], "left_wrist");
    assert.equal(data.names[64], "right_little_4");
    assert.deepEqual(data.frames[0].people[0].points[9], [100, 60]);
    assert.equal(data.frames[0].people.length, 1);
    assert.equal(data.fps, fps ?? null);
    assert.equal(data.frames[0].timeSeconds, 1.52);
    assert.ok(!JSON.stringify(data).includes("image"));
  }
});
