// Generate detections from the actual Motorway opening frame using the same
// YOLO26n ONNX weights, WASM runtime and post-processing as the web studio.
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web/wasm";
import { detectionRows } from "./track.mjs";

const [width, height, size, dx, dy] = process.argv.slice(2).map(Number);
const bytes = readFileSync(0);
if (bytes.length !== 3 * size * size) throw Error("Invalid RGB input");
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(
  readFileSync("dist/models/yolo26n.onnx"),
  { executionProviders: ["wasm"] },
);
const labels = JSON.parse(readFileSync("dist/models/labels.json", "utf8"));
const input = Float32Array.from(bytes, (channel) => channel / 255);
const { detections } = await session.run({
  images: new ort.Tensor("float32", input, [1, 3, size, size]),
});
const scale = Math.min(size / width, size / height);
const rows = detectionRows(detections, labels, width, height, scale, dx, dy);
process.stdout.write(JSON.stringify(rows));
detections.dispose();
await session.release();
