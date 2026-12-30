import { Muxer, ArrayBufferTarget } from "mp4-muxer";
import { strToU8, zipSync } from "fflate";
import { canvas, detect } from "./inference.js";
import { Tracker, score } from "./track.mjs";
const modes = ["Overlap", "Motion"];
function mask(frame, cfg) {
  const c = canvas(frame.width, frame.height),
    g = c.getContext("2d");
  g.drawImage(frame, 0, 0);
  g.fillStyle = "#787878";
  const [x, y, r, b] = cfg.rect;
  g.fillRect(x * c.width, y * c.height, (r - x) * c.width, (b - y) * c.height);
  return c;
}
async function encode(cfg, d, tracks, frame, progress) {
  const scale = Math.min(1, 640 / cfg.width, 360 / cfg.height),
    w = 2 * Math.floor((cfg.width * scale) / 2),
    h = 2 * Math.floor((cfg.height * scale) / 2);
  const c = canvas(2 * w, 2 * h),
    g = c.getContext("2d");
  const mux = new Muxer({
    target: new ArrayBufferTarget(),
    video: { codec: "avc", width: c.width, height: c.height },
    fastStart: "in-memory",
  });
  let error;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => mux.addVideoChunk(chunk, meta),
    error: (e) => (error = e),
  });
  encoder.configure({
    codec: "avc1.420028",
    width: c.width,
    height: c.height,
    bitrate: 2800000,
    framerate: cfg.fps,
    latencyMode: "realtime",
    avc: { format: "avc" },
  });
  try {
    for (let i = 0; i < cfg.count; i++) {
      if (i % 50 === 0 || i === cfg.count - 1)
        progress("Encoding " + d + " ms · " + (i + 1) + " / " + cfg.count);
      if (error) throw error;
      const f = await frame(cfg.source, i);
      const hidden =
        i >= cfg.start && i < cfg.start + cfg.lengths[d] ? mask(f, cfg) : f;
      modes.forEach((mode, k) =>
        [0, d].forEach((ms, j) => {
          g.save();
          g.translate(j * w, k * h);
          g.drawImage(ms ? hidden : f, 0, 0, w, h);
          g.lineWidth = 1.8;
          g.font = "bold 12px system-ui";
          for (const o of tracks[mode + "-" + ms][i]) {
            const [x, y, r, b] = o.box.map((n) => n * scale);
            g.strokeStyle = g.fillStyle = "#47ffe0";
            g.strokeRect(x, y, r - x, b - y);
            g.fillText("#" + o.id, x, y - 2);
          }
          g.fillStyle = "#0b1a38";
          g.fillRect(0, 0, w, 23);
          g.fillStyle = "white";
          g.fillText(
            mode + "  /  " + (ms ? ms + " ms" : "Original") + "  ·  F" + i,
            9,
            16,
          );
          g.restore();
        }),
      );
      const v = new VideoFrame(c, {
        timestamp: Math.round((i * 1e6) / cfg.fps),
        duration: Math.round(1e6 / cfg.fps),
      });
      encoder.encode(v, { keyFrame: i % 20 === 0 });
      v.close();
      if (encoder.encodeQueueSize > 10) await encoder.flush();
    }
    await encoder.flush();
    if (error) throw error;
    mux.finalize();
    return new Uint8Array(mux.target.buffer);
  } finally {
    if (encoder.state !== "closed") encoder.close();
  }
}
export async function study(cfg, frame, progress) {
  const { start, durations, fps, count, anchors } = cfg;
  if (!window.VideoEncoder)
    throw Error("Use Chrome or Safari with WebCodecs for new experiments.");
  if (
    !anchors[start - 1] ||
    Math.max(...Object.keys(anchors).map(Number)) <
      start +
        Math.round((fps * Math.max(...durations)) / 1000) +
        Math.round(fps) -
        1
  )
    throw Error("Mark the target before and after the mask.");
  cfg.lengths = Object.fromEntries(
    durations.map((d) => [d, Math.round((fps * d) / 1000)]),
  );
  cfg.trackers = modes;
  const variants = [0, ...durations],
    tracks = {},
    trackers = {};
  for (const mode of modes)
    for (const d of variants) {
      const key = mode + "-" + d;
      tracks[key] = [];
      trackers[key] = new Tracker(mode);
    }
  // Detection depends on pixels alone. Reuse identical frames across all variants.
  for (let i = 0; i < count; i++) {
    progress("Analyzing " + (i + 1) + " / " + count);
    const f = await frame(cfg.source, i),
      clean = await detect(f, cfg);
    const hidden =
      i >= start && i < start + Math.max(...Object.values(cfg.lengths))
        ? await detect(mask(f, cfg), cfg)
        : null;
    for (const mode of modes)
      for (const d of variants) {
        const key = mode + "-" + d;
        tracks[key].push(
          trackers[key].step(
            d && hidden && i < start + cfg.lengths[d] ? hidden : clean,
          ),
        );
      }
  }
  const results = [],
    bytes = {},
    files = {};
  for (const d of durations) {
    progress("Encoding " + d + " ms");
    bytes[d + ".mp4"] = await encode(cfg, d, tracks, frame, progress);
    for (const tracker of modes) {
      const end = start + cfg.lengths[d],
        [clean, masked] = [0, d].map((ms) =>
          score(tracks[tracker + "-" + ms], cfg, end),
        );
      const k = clean.observations.findIndex(
        (v, i) =>
          Number.isInteger(clean.before) &&
          Number.isInteger(masked.before) &&
          (v === clean.before) !== (masked.observations[i] === masked.before),
      );
      results.push({
        tracker,
        duration: d,
        clean,
        masked,
        divergence: k < 0 ? null : end + k,
      });
    }
  }
  const data = { config: cfg, results };
  const summary = results.map((r) => [
    r.tracker,
    r.duration,
    r.clean.status,
    r.masked.status,
    r.masked.ms ?? "",
    r.divergence ?? "",
  ]);
  bytes["summary.csv"] = strToU8(
    [
      "Tracker,Mask ms,Original,Masked,Recovery ms,First difference",
      ...summary.map((a) => a.join(",")),
    ].join("\n"),
  );
  bytes["experiment.json"] = strToU8(JSON.stringify(data, null, 2));
  bytes["tracks.json"] = strToU8(JSON.stringify(tracks));
  bytes["report.html"] = strToU8(
    '<!doctype html><meta charset="utf-8"><title>Occluvane results</title><style>body{font:16px system-ui;color:#12234b;margin:5%}td,th{padding:12px;text-align:left;border-bottom:1px solid #cee}</style><h1>Occluvane · ID recovery</h1><p>First three consecutive matching frames within one second.</p><table><tr><th>Tracker<th>Mask (ms)<th>Original<th>Masked<th>Recovery (ms)<th>First difference</tr>' +
      summary.map((row) => "<tr><td>" + row.join("<td>") + "</tr>").join("") +
      "</table>",
  );
  for (const [k, b] of Object.entries(bytes))
    files[k] = new Blob([b], {
      type: k.endsWith(".mp4")
        ? "video/mp4"
        : k.endsWith(".html")
          ? "text/html"
          : k.endsWith(".csv")
            ? "text/csv"
            : "application/json",
    });
  files["bundle.zip"] = new Blob([zipSync(bytes, { level: 0 })], {
    type: "application/zip",
  });
  return { results: data, files };
}
