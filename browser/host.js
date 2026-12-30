import { createFile } from "mp4box";
import { openVideo, seekVideo } from "./media.mjs";
import { detect, poses, canvas, loadDetector } from "./inference.js";
import { Tracker } from "./track.mjs";
import { study } from "./lab.js";
const store = new Promise((ok, no) => {
  const req = indexedDB.open("occluvane-studio", 1);
  req.onupgradeneeded = () => {
    for (const k of ["clips", "runs"]) req.result.createObjectStore(k);
  };
  req.onsuccess = () => ok(req.result);
  req.onerror = () => no(req.error);
});
async function db(table, op, ...args) {
  const tx = (await store).transaction(
    table,
    op.startsWith("get") ? "readonly" : "readwrite",
  );
  return new Promise((ok, no) => {
    const r = tx.objectStore(table)[op](...args);
    tx.oncomplete = () => ok(r.result);
    tx.onabort = () => no(tx.error);
  });
}
const catalog = {},
  inputs = new Map(),
  thumbs = {},
  sessions = new Map();
let job = {},
  loaded = false;
const samples = new Map();
function input(key, url, fromTap = false) {
  const task = openVideo(url, fromTap);
  inputs.set(key, task);
  task.catch(() => {
    if (inputs.get(key) === task) inputs.delete(key);
    if (url.startsWith("blob:")) URL.revokeObjectURL(url);
  });
  return task;
}
function prime(key) {
  if (samples.has(key) && !inputs.has(key))
    input(key, "/samples/" + key + ".mp4", true);
}
async function readFrame(key, i) {
  const meta = catalog[key];
  if (!meta) throw Error("Choose an available video.");
  if (!inputs.has(key)) {
    const url = key.startsWith("clip")
      ? URL.createObjectURL((await db("clips", "get", key)).file)
      : "/samples/" + key + ".mp4";
    input(key, url);
  }
  const v = await inputs.get(key);
  const time = Math.min(v.duration - 0.0001, (i + 0.4) / meta.fps);
  try {
    await seekVideo(v, time);
  } catch (error) {
    inputs.delete(key);
    if (v.src.startsWith("blob:")) URL.revokeObjectURL(v.src);
    throw error;
  }
  const f = canvas(v.videoWidth, v.videoHeight);
  f.getContext("2d").drawImage(v, 0, 0);
  return f;
}
let pending = Promise.resolve();
function frame(...args) {
  const task = pending.then(() => readFrame(...args));
  pending = task.catch(() => {});
  return task;
}
async function previewFrame(key) {
  const sample = samples.get(key);
  if (sample?.url) {
    const image = new Image();
    image.src = sample.url;
    try {
      await image.decode();
      return image;
    } catch {
      // A stale or unavailable still should not prevent video playback.
    }
  }
  return frame(key, 0);
}
async function crop(key, i, rect) {
  const f = i === 0 ? await previewFrame(key) : await frame(key, i);
  const [x, y, w, h] = rect,
    cut = canvas(w, h);
  cut.getContext("2d").drawImage(f, x, y, w, h, 0, 0, w, h);
  return cut.toDataURL("image/png");
}
function unique(name, key) {
  const values = new Set([
    "webcam",
    ...Object.values(catalog)
      .filter((v) => v.source !== key)
      .map((v) => v.name.toLowerCase()),
  ]);
  let n = name;
  for (let i = 2; values.has(n.toLowerCase()); i++)
    n = name.slice(0, 76) + " (" + i + ")";
  return n;
}
const videoSuffix =
  /\.(mp4|mpeg-?4|mp4v|m4v|mov|qt|webm|mkv|avi|mpg|mpeg|mpe|ts|mts|m2ts|3gp|3g2|wmv|asf|flv|f4v|ogv|ogg|vob|mxf|divx|m2v|h264|hevc)$/i;
function convertVideo(buffer, progress, signal) {
  return new Promise((resolve, reject) => {
    const worker = new Worker("/runtime/import-worker.js?v=2", {
      type: "module",
    });
    function finish(error, output) {
      clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
      worker.terminate();
      if (error) reject(error);
      else resolve(new Blob([output], { type: "video/mp4" }));
    }
    const cancel = () =>
      finish(new DOMException("Import cancelled", "AbortError"));
    const timer = setTimeout(
      () => finish(Error("Conversion timed out. Try a shorter clip.")),
      900000,
    );
    signal?.addEventListener("abort", cancel, { once: true });
    worker.onerror = () =>
      finish(
        Error(
          "Could not load the video converter. Check your connection or try an H.264 MP4.",
        ),
      );
    worker.onmessage = ({ data }) => {
      if (data.error) finish(Error(data.error));
      else if (data.output) finish(null, data.output);
      else
        progress(
          data.progress
            ? "Converting video · " + data.progress + "%"
            : "Converting video…",
        );
    };
    progress("Loading video converter…");
    worker.postMessage(buffer, [buffer]);
  });
}
function mp4Track(buffer) {
  if (
    String.fromCharCode(
      ...new Uint8Array(buffer, 0, Math.min(8, buffer.byteLength)),
    ).slice(4) !== "ftyp"
  )
    return;
  try {
    // Only read the index. The decoder uses the original Blob.
    const parser = createFile(false);
    let track;
    parser.onReady = (info) => (track = info.videoTracks[0]);
    buffer.fileStart = 0;
    parser.appendBuffer(buffer);
    parser.flush();
    return track;
  } catch {
    return undefined;
  }
}
async function inspect(file, count) {
  if (!Number.isSafeInteger(count) || count < 1)
    throw Error("No readable video frames were found.");
  const url = URL.createObjectURL(file);
  let v;
  try {
    v = await openVideo(url);
    const width = v.videoWidth,
      height = v.videoHeight;
    if (!Number.isFinite(v.duration) || v.duration <= 0 || !width || !height)
      throw Error("Cannot read the video dimensions or duration.");
    if (width * height > 3840 * 2160)
      throw Error("Video resolution exceeds 4K. Use 3840 × 2160 or lower.");
    const c = canvas(
      192,
      Math.max(1, Math.min(768, Math.round((192 * height) / width))),
    );
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
    const thumb = c.toDataURL("image/jpeg"),
      fps = count / v.duration;
    if (count > 1) {
      await seekVideo(v, (count - 0.6) / fps);
    }
    return { thumb, width, height, count, fps };
  } finally {
    if (v) {
      v.removeAttribute("src");
      v.load();
    }
    URL.revokeObjectURL(url);
  }
}
async function upload(file, progress = () => {}, signal) {
  if (!file.size || file.size > 256 * 1024 ** 2)
    throw Error("Choose a nonempty video up to 256 MB.");
  const buffer = await file.arrayBuffer();
  const hash = await crypto.subtle.digest("SHA-256", buffer);
  const key =
    "clip" +
    Array.from(new Uint8Array(hash), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
  if (catalog[key]) return catalog[key];
  const track = mp4Track(buffer);
  if (track?.video?.width * track?.video?.height > 3840 * 2160)
    throw Error("Video resolution exceeds 4K. Use 3840 × 2160 or lower.");
  let playable = file,
    details;
  // Most MP4s and compatible QuickTime files won't need the converter.
  if (
    track?.nb_samples &&
    /^(avc1|avc3|hvc1|hev1|av01|vp09)/.test(track.codec)
  ) {
    playable = file.slice(0, file.size, "video/mp4");
    try {
      details = await inspect(playable, track.nb_samples);
    } catch {
      /* Try decoding the actual stream in FFmpeg. */
    }
  }
  if (!details) {
    playable = await convertVideo(buffer, progress, signal);
    progress("Checking converted video…");
    const converted = mp4Track(await playable.arrayBuffer());
    details = await inspect(playable, converted?.nb_samples);
  }
  const { thumb, ...properties } = details;
  const name = unique(
    file.name.replace(videoSuffix, "").trim().slice(0, 85) || "Imported video",
  );
  const meta = { source: key, name, ...properties };
  try {
    await db("clips", "put", { meta, file: playable, thumb }, key);
  } catch (err) {
    if (err.name === "QuotaExceededError")
      throw Error(
        "Browser storage is full. Free space or import a smaller video.",
      );
    throw err;
  }
  thumbs[key] = thumb;
  catalog[key] = meta;
  return meta;
}
let sequence = Promise.resolve();
function infer(f, opts, tracker) {
  const work = sequence.then(async () => {
    const rows = tracker.step(await detect(f, opts));
    if (opts.pose) {
      try {
        await poses(f, rows);
      } catch (err) {
        const notice = document.getElementById("notice");
        notice.hidden = false;
        notice.textContent =
          "Body tracking unavailable. Check WebGL and your connection, then reload. Object tracking is still active.";
        console.warn("Pose model unavailable", err.message);
      }
    }
    return rows;
  });
  sequence = work.catch(() => {});
  return work;
}
let urls = {};
async function loadReplay(key) {
  for (const url of Object.values(urls)) URL.revokeObjectURL(url);
  urls = {};
  if (key === "scene0")
    return fetch("/runs/scene0/experiment.json").then((r) => r.json());
  const item = await db("runs", "get", key);
  for (const [k, blob] of Object.entries(item.files))
    urls[k] = URL.createObjectURL(blob);
  return item.results;
}
async function api(path, p, progress, signal) {
  if (path === "/state") {
    if (!loaded) {
      const presets = await fetch("/catalog.json").then((r) => r.json());
      for (const [key, { preview, ...meta }] of Object.entries(presets)) {
        catalog[key] = meta;
        samples.set(key, preview);
      }
      for (const k of await db("clips", "getAllKeys")) {
        const { meta, thumb } = await db("clips", "get", k);
        catalog[k] = meta;
        thumbs[k] = thumb;
      }
      loaded = true;
    }
    return {
      sources: { ...catalog },
      device: "wasm",
      devices: ["wasm"],
      runs: [...(await db("runs", "getAllKeys")).reverse(), "scene0"],
      job,
    };
  }
  if (path === "/upload") return upload(p, progress, signal);
  if (path.startsWith("/videos/")) {
    const key = p.source,
      entry = await db("clips", "get", key);
    if (!entry) throw Error("Select an imported video.");
    if (path.endsWith("delete")) {
      await db("clips", "delete", key);
      if (inputs.has(key)) {
        const v = await inputs.get(key);
        URL.revokeObjectURL(v.src);
        inputs.delete(key);
      }
      delete catalog[key];
      delete thumbs[key];
      return { deleted: key };
    }
    const name = p.name.trim().replace(videoSuffix, "").trim();
    if (!name || name.length > 85 || unique(name, key) !== name)
      throw Error("Choose a unique video name.");
    entry.meta.name = name;
    await db("clips", "put", entry, key);
    return (catalog[key] = entry.meta);
  }
  if (path === "/stop") {
    sessions.delete(p.session);
    return {};
  }
  if (path === "/preview") {
    const tracker = new Tracker(p.tracker),
      frames = [];
    const preset = samples.get(p.source);
    if (
      preset?.detections &&
      preset.model === p.model &&
      preset.size === p.size &&
      !(p.pose && preset.detections.some((row) => row.label === "person"))
    ) {
      // Only the matching sample and settings may use the build-time detections.
      frames.push(tracker.step(preset.detections));
      // Warm the detector without blocking the first visible result.
      loadDetector(p).catch(() => {});
    } else {
      const f = p.image || (await previewFrame(p.source));
      frames.push(await infer(f, p, tracker));
    }
    return { device: "wasm", frames };
  }
  if (path === "/next") {
    if (!sessions.has(p.session))
      sessions.set(p.session, {
        i: p.offset || 0,
        tracker: new Tracker(p.tracker),
      });
    const s = sessions.get(p.session);
    if (!p.image && s.i >= catalog[p.source].count) return { done: true };
    const f = p.image || (await frame(p.source, s.i));
    const rows = await infer(f, p, s.tracker);
    return { canvas: f, rows, index: ++s.i, device: "wasm" };
  }
  if (path.startsWith("/runs/")) return loadReplay(path.split("/")[2]);
  if (path === "/job") return job;
  if (path === "/run") {
    if (job.status === "running")
      throw Error("An experiment is already running.");
    const key =
      new Date()
        .toISOString()
        .replace(/[-:]/g, "")
        .replace("T", "-")
        .slice(0, 15) +
      "-" +
      crypto.randomUUID().slice(0, 6);
    job = { status: "running", key, stage: "Preparing frames" };
    study(
      { ...catalog[p.source], ...p, device: "wasm" },
      frame,
      (msg) => (job.stage = msg),
    )
      .then((result) => db("runs", "put", result, key))
      .then(() => (job.status = "ready"))
      .catch((e) => {
        job.status = "error";
        job.stage = e.message;
      });
    return { ...job };
  }
  throw Error("Unknown studio command.");
}
window.StudioHost = {
  api,
  prime,
  previewFrame,
  frame,
  crop,
  thumbnail: (k) => thumbs[k] || "/thumbnail/" + k + ".jpg",
  link: (k, f) => urls[f] || "/runs/" + k + "/" + f,
};
