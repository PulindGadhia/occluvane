import * as ort from "onnxruntime-web/wasm";
import {
  FilesetResolver,
  PoseLandmarker,
  HandLandmarker,
} from "@mediapipe/tasks-vision";
import { overlap, decode } from "./track.mjs";

ort.env.wasm.wasmPaths = location.origin + "/runtime/";
ort.env.wasm.numThreads = crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 2)
  : 1;
const memo = new Map();
function once(k, load) {
  if (!memo.has(k))
    memo.set(
      k,
      load().catch((e) => {
        memo.delete(k);
        throw e;
      }),
    );
  return memo.get(k);
}
export function canvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}
export async function detect(frame, opts) {
  const [model, labels] = await Promise.all([
    once(opts.model, () =>
      ort.InferenceSession.create("/models/yolo26" + opts.model + ".onnx", {
        executionProviders: ["wasm"],
      }),
    ),
    once("labels", () => fetch("/models/labels.json").then((r) => r.json())),
  ]);
  const n = opts.size || 512,
    w = frame.width,
    h = frame.height,
    scale = Math.min(n / w, n / h);
  const dx = Math.round((n - w * scale) / 2),
    dy = Math.round((n - h * scale) / 2);
  const g = canvas(n, n).getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#727272";
  g.fillRect(0, 0, n, n);
  g.drawImage(frame, dx, dy, Math.round(w * scale), Math.round(h * scale));
  const rgb = g.getImageData(0, 0, n, n).data,
    plane = n * n,
    input = new Float32Array(3 * plane);
  for (let j = 0; j < plane; j++) {
    input[j] = rgb[4 * j] / 255;
    input[j + plane] = rgb[4 * j + 1] / 255;
    input[j + 2 * plane] = rgb[4 * j + 2] / 255;
  }
  const result = await model.run({
    images: new ort.Tensor("float32", input, [1, 3, n, n]),
  });
  const out = decode(result.detections, labels.length),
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
  result.detections.dispose();
  return rows;
}
const body = [
  0,
  2,
  5,
  7,
  8,
  11,
  12,
  13,
  14,
  15,
  16,
  23,
  24,
  25,
  26,
  27,
  28,
  31,
  null,
  29,
  32,
  null,
  30,
];
async function landmarkModel(name) {
  const files = await once("files", () =>
    FilesetResolver.forVisionTasks("/runtime"),
  );
  return once(name, () =>
    (name === "pose" ? PoseLandmarker : HandLandmarker).createFromOptions(
      files,
      {
        baseOptions: { modelAssetPath: "/models/" + name + ".task" },
        runningMode: "IMAGE",
        ...(name === "pose"
          ? {
              minPoseDetectionConfidence: 0.32,
              minPosePresenceConfidence: 0.35,
            }
          : { numHands: 2, minHandDetectionConfidence: 0.4 }),
      },
    ),
  );
}
export async function poses(frame, rows) {
  for (const row of rows) {
    const [l, t, r, b] = row.box;
    if (row.label !== "person" || b - t < 30) continue;
    const span = Math.max(b - t, r - l),
      side = span * 1.22,
      x = (l + r - side) / 2,
      y = (t + b - side) / 2;
    const n = Math.min(640, Math.max(256, Math.ceil(side))),
      patch = canvas(n, n);
    patch
      .getContext("2d")
      .drawImage(
        frame,
        (-x * n) / side,
        (-y * n) / side,
        (frame.width * n) / side,
        (frame.height * n) / side,
      );
    const pts = (await landmarkModel("pose")).detect(patch).landmarks[0];
    if (!pts) continue;
    function pixel(p) {
      if (!p || (p.visibility ?? 1) < 0.42) return null;
      const u = x + p.x * side,
        v = y + p.y * side;
      return u >= 0 &&
        v >= 0 &&
        u < frame.width &&
        v < frame.height &&
        u >= l - 0.1 * span &&
        u <= r + 0.1 * span &&
        v >= t - 0.1 * span &&
        v <= b + 0.1 * span
        ? [u, v]
        : null;
    }
    const pose = Array(65).fill(null);
    body.forEach((id, k) => {
      if (id !== null) pose[k] = pixel(pts[id]);
    });
    if (pose.slice(5, 17).filter(Boolean).length < 3) continue;
    row.pose = pose;
    if (span < 145 || !(pose[9] || pose[10])) continue;
    for (const hand of (await landmarkModel("hand")).detect(patch).landmarks) {
      const h = hand.map(pixel);
      if (!h[0]) continue;
      const dist = (i) =>
        pose[i]
          ? Math.hypot(h[0][0] - pose[i][0], h[0][1] - pose[i][1])
          : Infinity;
      const wrist = dist(9) < dist(10) ? 9 : 10;
      if (dist(wrist) < span * 0.14)
        pose.splice(wrist === 9 ? 23 : 44, 21, ...h);
    }
  }
}
