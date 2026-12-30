"use strict";
const host = window.StudioHost;
let facing = "user";

const $ = (id) => document.getElementById(id),
  c = $("canvas"),
  ctx = c.getContext("2d"),
  movie = $("movie");
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let state,
  page = "live",
  src,
  frame = 0,
  base,
  mode = "",
  origin,
  draft,
  rect,
  anchors,
  start,
  active = false,
  token = 0,
  stream,
  recorder,
  revision = 0,
  session,
  runKey,
  currentMs,
  results,
  previewRows = [];
const options = () => ({
  model: $("model").value,
  tracker: $("tracker").value,
  device: $("device").value,
  ...(page === "live"
    ? { size: Number($("size").value), pose: $("pose").checked }
    : {}),
  source: $("source").value,
});
const deviceLabels = {
  "cuda:0": "NVIDIA GPU · CUDA",
  mps: "Apple GPU · MPS",
  cpu: "CPU",
  wasm: "Browser CPU · WebAssembly",
};
function showProcessor(actual) {
  const requested = $("device").value;
  const key = actual || (requested === "auto" ? state.device : requested);
  $("processorName").textContent =
    (actual ? "Detection used " : "Selected ") + (deviceLabels[key] ?? key);
}
function setupProcessors() {
  const select = $("device");
  const previous = select.value;
  select.replaceChildren(
    new Option("Auto (recommended)", "auto"),
    ...state.devices.map((d) => new Option(deviceLabels[d] ?? d, d)),
  );
  select.value = state.devices.includes(previous) ? previous : "auto";
  showProcessor();
}
const durations = () =>
  [...document.querySelectorAll("#durations input:checked")].map(
    (x) => +x.value,
  );
function notice(msg = "") {
  $("notice").hidden = !msg;
  $("notice").textContent = msg;
  if (msg) $("notice").scrollIntoView({ block: "nearest" });
}
function fail(e) {
  notice(e.message || String(e));
}
async function api(path, p) {
  if (host) return host.api(path, p);
  const res = await fetch(
    path,
    p
      ? {
          method: "POST",
          headers: {
            "X-Occluvane": "studio",
            ...(p instanceof File
              ? { "X-Video-Name": encodeURIComponent(p.name.slice(0, 240)) }
              : {}),
          },
          body: p instanceof File ? p : JSON.stringify(p),
        }
      : {},
  );
  if (!res.ok) throw Error("Local server error " + res.status);
  const data = await res.json();
  if (data.error) throw Error(data.error);
  return data;
}
async function image(url) {
  const im = new Image();
  im.src = url;
  await im.decode();
  return im;
}
function resize(im) {
  c.width = im.videoWidth || im.width;
  c.height = im.videoHeight || im.height;
}
function clock() {
  $("seek").value = frame;
  $("seek").style.setProperty(
    "--progress",
    (100 * frame) / Math.max(1, Number($("seek").max)) + "%",
  );
  $("time").textContent = "F " + String(frame).padStart(3, "0");
  $("spec").textContent = src
    ? src.width + " × " + src.height + "  /  " + src.fps.toFixed(1) + " fps"
    : "Webcam";
}

const colors = {
  car: "#83ccff",
  truck: "#e1fa58",
  bus: "#d9a7ff",
  person: "#ffb077",
  bicycle: "#87f2b8",
  motorcycle: "#f3aaea",
};
const historyById = new Map();
const bodyHistory = new Map();
// Only export one continuous pass. Seeking can start a different ID sequence.
const motionRows = new Map();
function trackBody(rows, index) {
  BodyPose.update(bodyHistory, rows, index);
  if (src && rows.some((o) => o.pose)) motionRows.set(index, rows);
}
let focusId = null,
  pendingFocus = null,
  resumeClip = null;
// A new tracker may assign different IDs. Match the selection by position
// on the same frame, never by numeric ID across independent sessions.
function restoreFocus(rows, index) {
  if (!pendingFocus || index < pendingFocus.index) return;
  const { index: target, object } = pendingFocus;
  pendingFocus = null;
  if (index !== target) return;
  const [x, y, r, b] = object.box;
  let best = 0.55;
  for (const row of rows) {
    if (
      row.id == null ||
      (row.label !== object.label && row.rawLabel !== object.rawLabel)
    )
      continue;
    const [l, t, u, v] = row.box;
    const intersection =
      Math.max(0, Math.min(r, u) - Math.max(x, l)) *
      Math.max(0, Math.min(b, v) - Math.max(y, t));
    const overlap =
      intersection / ((r - x) * (b - y) + (u - l) * (v - t) - intersection);
    if (overlap > best) {
      best = overlap;
      focusId = row.id;
    }
  }
}
const drafts = new Map();
function clearHistory() {
  historyById.clear();
  bodyHistory.clear();
  focusId = null;
  pendingFocus = null;
}
function selectObject(id) {
  pendingFocus = null;
  focusId = focusId === id ? null : id;
  if (!active && src && base) paint();
  flash();
}
const seen = new Map();
const labelMemory = new Map();
const symbolPaths = {
  car: "M3 17V11L6 5H18L21 11V17H3ZM4 11H20M6 14H8M16 14H18M5 17V19M19 17V19",
  truck:
    "M2 16V5H14V16H9M14 8H18L22 13V16H20M14 16H16M2 16H5M5 17A2 2 0 1 0 9 17A2 2 0 1 0 5 17M16 17A2 2 0 1 0 20 17A2 2 0 1 0 16 17",
  person: "M9 5A3 3 0 1 0 15 5A3 3 0 1 0 9 5M5 20V17Q5 11 12 11T19 17V20Z",
};
function showTotals(el, rows) {
  const totals = Photos.counts(rows);
  const signature = JSON.stringify([...totals]);
  if (el.dataset.counts === signature) return;
  el.dataset.counts = signature;
  const chips = [];
  for (const [name, n] of totals) {
    const chip = document.createElement("span");
    if (Object.hasOwn(symbolPaths, name))
      chip.innerHTML =
        '<svg viewBox="0 0 24 24" aria-hidden="true" class="icon"><path d="' +
        symbolPaths[name] +
        '"/></svg>';
    const num = document.createElement("b");
    num.textContent = n;
    chip.append(name.charAt(0).toUpperCase() + name.slice(1), num);
    chips.push(chip);
  }
  el.replaceChildren(...chips);
}
function viewLog(show) {
  $("nowTab").setAttribute("aria-pressed", String(!show));
  $("seenTab").setAttribute("aria-pressed", String(show));
  $("seenPanel").hidden = !show;
  $("nowPanel").hidden = show;
}
$("nowTab").onclick = () => viewLog(false);
$("seenTab").onclick = () => viewLog(true);
function resetPhotos() {
  seen.clear();
  labelMemory.clear();
  $("gallery").replaceChildren();
  $("seenCount").textContent = "0";
  $("seenTab").hidden = !src;
  $("seenHint").textContent =
    "Start tracking a clip to collect one photo per ID.";
  showTotals($("totalSeen"), []);
  viewLog(false);
}
const objectName = (o) => o.label + " #" + (o.id ?? "?");
const frameName = (index) => "F " + String(index).padStart(3, "0");
function openPhoto(o, index, raw) {
  const dims = Photos.bounds(
    o,
    src?.width ?? raw.width,
    src?.height ?? raw.height,
  );
  if (!dims) return;
  const photo = $("actual"),
    link = $("savePhoto");
  const label = objectName(o);
  $("photoTitle").textContent = label;
  $("photoInfo").textContent =
    frameName(index) +
    " · Frame prediction " +
    (o.rawLabel ?? o.label) +
    " " +
    Math.round(o.confidence * 100) +
    "% · " +
    dims[2] +
    " × " +
    dims[3] +
    " px";
  $("photoSource").textContent =
    sourceName($("source").value) + " · Original crop";
  const key = src?.source ?? "webcam";
  let url;
  if (src) {
    url = "/photo/" + key + "/" + index + "/" + dims.join("_") + ".png";
  } else {
    const crop = document.createElement("canvas");
    if (!Photos.draw(crop, raw, o, true)) return;
    url = crop.toDataURL("image/png");
  }
  link.download =
    "Occluvane-" +
    key +
    "-" +
    o.label +
    "-" +
    (o.id ?? "pending") +
    "-F" +
    index +
    ".png";
  link.hidden = photo.hidden = true;
  $("photoState").textContent = "Loading photo…";
  photo.alt = label + " · frame " + index;
  photo.onload = () => {
    if (!photo.hasAttribute("src")) return;
    link.href = url;
    link.hidden = photo.hidden = false;
    $("photoState").textContent = "";
  };
  photo.onerror = () => {
    $("photoState").textContent =
      "Photo unavailable. Reload the clip to try again.";
  };
  if (host && src) {
    const request = crypto.randomUUID();
    photo.dataset.request = request;
    host
      .crop(key, index, dims)
      .then((data) => {
        if (photo.dataset.request === request) photo.src = data;
      })
      .catch(() => photo.onerror?.());
  } else photo.src = url;
  $("photo").showModal();
}
$("photo").onclose = () => {
  $("actual").onload = $("actual").onerror = null;
  delete $("actual").dataset.request;
  $("actual").removeAttribute("src");
  $("savePhoto").removeAttribute("href");
};
function collectPhotos(rows, raw, index) {
  if (!src) return;
  const changes = Photos.remember(seen, raw, rows, index);
  if (!changes.length) return;
  for (const { row: o, index } of changes) {
    let button = $("track-photo-" + o.id);
    if (!button) {
      button = document.createElement("button");
      button.id = "track-photo-" + o.id;
      button.innerHTML = "<canvas></canvas><span></span><small></small>";
      $("gallery").append(button);
    }
    const [thumb, name, at] = button.children;
    Photos.draw(thumb, raw, o);
    name.textContent = objectName(o);
    at.textContent = frameName(index);
    button.onclick = () => openPhoto(o, index);
  }
  $("seenCount").textContent = seen.size;
  showTotals(
    $("totalSeen"),
    Array.from(seen.values(), (v) => v.row),
  );
  $("seenHint").textContent =
    "One photo per tracking ID in this run. ID changes can count an object twice.";
}
function objectList(rows, raw, index) {
  const list = $("objects");
  const remaining = new Map(
    [...list.children].map((el) => [el.dataset.key, el]),
  );
  if (!rows.some((o) => o.id === focusId)) focusId = null;
  $("focusHint").textContent =
    focusId == null
      ? "Click a photo to enlarge it or a label to follow its ID."
      : "Following #" + focusId + " · Click its label again to clear";
  $("focusHint").hidden = !rows.length;
  for (const [position, o] of rows.entries()) {
    const key = String(o.id ?? "new" + position);
    let row = remaining.get(key);
    if (!row) {
      row = document.createElement("div");
      row.className = "row";
      row.dataset.key = key;
      row.innerHTML =
        '<button class="thumbnail"><canvas></canvas><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 10V4H10M14 4H20V10M20 14V20H14M10 20H4V14"/></svg></button><button class="follow"><span></span><b></b><small></small></button>';
      list.append(row);
    }
    remaining.delete(key);
    const [photo, follow] = row.children;
    const [name, id, score] = follow.children;
    const thumb = photo.firstElementChild;
    const ok = raw && Photos.draw(thumb, raw, o);
    thumb.hidden = photo.disabled = !ok;
    photo.setAttribute("aria-label", "View photo of " + objectName(o));
    photo.title = "View " + objectName(o) + " · " + frameName(index);
    photo.onclick = () => openPhoto(o, index, raw);
    follow.disabled = o.id == null;
    follow.onclick = () => selectObject(o.id);
    name.textContent = o.label;
    id.textContent = "#" + (o.id ?? "?");
    score.textContent =
      o.rawLabel === o.label ? Math.round(o.confidence * 100) + "%" : "—";
    score.title =
      "Frame prediction " +
      o.rawLabel +
      " " +
      Math.round(o.confidence * 100) +
      "%";
    const selected = String(focusId != null && o.id === focusId);
    follow.setAttribute("aria-pressed", selected);
    row.dataset.focus = selected;
  }
  for (const el of remaining.values()) el.remove();
}
function sample(rows, index) {
  for (const [key, item] of historyById) {
    if (index - item.last > 3) historyById.delete(key);
  }
  for (const o of rows) {
    if (o.id == null) continue;
    const [x, y, r, b] = o.box;
    const item = historyById.get(o.id) || { points: [] };
    item.last = index;
    item.points.push([(x + r) / 2, b]);
    if (item.points.length > 18) item.points.shift();
    historyById.set(o.id, item);
  }
}
function poseSummary(rows) {
  const enabled = $("pose").checked;
  const poses = rows.filter((o) => o.pose);
  const gestures = poses
    .filter((o) => o.gesture)
    .map((o) => "#" + o.id + " · " + o.gesture);
  const exportable = src && motionRows.size > 0;
  $("poseBar").hidden =
    page !== "live" ||
    !enabled ||
    !(
      poses.length ||
      exportable ||
      !src ||
      rows.some((o) => o.rawLabel === "person")
    );
  $("motionExport").hidden = !exportable;
  $("poseState").textContent = gestures.length
    ? gestures.join("  /  ")
    : poses.length
      ? poses.length +
        " " +
        (poses.length === 1 ? "skeleton" : "skeletons") +
        " · " +
        poses.reduce((total, o) => total + o.pose.filter(Boolean).length, 0) +
        " landmarks"
      : !src
        ? "Keep your shoulders and wrists in view."
        : "No clear pose in this frame.";
}
$("motionExport").onclick = () => {
  if (!src || !motionRows.size) return;
  const frames = [];
  motionRows.forEach((batch, i) => {
    frames.push(BodyPose.motionFrame(batch, i, i / src.fps));
  });
  const link = document.createElement("a");
  link.download = "Occluvane-motion-" + src.source + ".json";
  link.href = URL.createObjectURL(BodyPose.motionBlob(src, frames));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
};
function display(rows, raw = base) {
  poseSummary(rows);
  objectList(rows, raw, frame);
  // Keep labels legible when a high-resolution video fits a narrow screen.
  const visibleWidth =
    Math.min(c.clientWidth, (c.clientHeight * c.width) / c.height) || c.width;
  const scale = Math.max(
      0.78,
      c.width / 950,
      Math.min(c.width / 350, (0.77 * c.width) / visibleWidth),
    ),
    tags = [];
  showTotals($("totalNow"), rows);
  $("count").textContent = rows.length;
  $("empty").hidden = !!rows.length;
  $("empty").textContent =
    !src && !active
      ? "Camera off. Start tracking to connect."
      : active
        ? "No active tracks in this frame."
        : "No tracks in this frame. Try playback or another view.";
  ctx.font = "bold " + Math.round(14 * scale) + "px monospace";

  for (const o of rows) {
    const [x, y, r, b] = o.box,
      color = colors[o.label] || "#63efce";
    if (focusId != null && focusId !== o.id) continue;
    const trail = historyById.get(o.id)?.points;
    ctx.strokeStyle = ctx.fillStyle = color;
    if ($("trails").checked && trail?.length > 1) {
      ctx.lineWidth = 2.7 * scale;
      for (let j = 1; j < trail.length; j++) {
        ctx.globalAlpha = 0.16 + (0.8 * j) / trail.length;
        ctx.beginPath();
        ctx.moveTo(...trail[j - 1]);
        ctx.lineTo(...trail[j]);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(...trail.at(-1), 3 * scale, 0, Math.PI * 2);
      ctx.fill();
    }
    if (focusId === o.id && focusId != null) {
      ctx.save();
      ctx.fillStyle = "rgba(3,14,43,.28)";
      ctx.beginPath();
      ctx.rect(0, 0, c.width, c.height);
      ctx.rect(x, y, r - x, b - y);
      ctx.fill("evenodd");
      ctx.restore();
    }
    ctx.lineWidth = 1.6 * scale;
    ctx.strokeRect(x, y, r - x, b - y);
    ctx.lineWidth = 3.3 * scale;
    const size = Math.min(10 * scale, (r - x) / 3, (b - y) / 3);
    for (const xx of [x, r])
      for (const yy of [y, b]) {
        ctx.beginPath();
        ctx.moveTo(xx + (xx === x ? size : -size), yy);
        ctx.lineTo(xx, yy);
        ctx.lineTo(xx, yy + (yy === y ? size : -size));
        ctx.stroke();
      }
    if ($("pose").checked && o.pose)
      BodyPose.draw(ctx, o, bodyHistory.get(o.id), $("trails").checked);
    const percent = Math.round(o.confidence * 100) + "%";
    const tag =
      o.label +
      " #" +
      (o.id ?? "?") +
      ($("confidence").checked && o.label === o.rawLabel ? " " + percent : "") +
      ($("pose").checked && o.gesture ? " · " + o.gesture : "");
    const w = Math.min(c.width, ctx.measureText(tag).width + 10 * scale),
      h = 21 * scale;
    let left = Math.max(0, Math.min(x, c.width - w)),
      top = Math.max(0, y - h);
    const overlaps = () =>
      tags.some(
        ([u, v, l]) => left < u + l && left + w > u && Math.abs(v - top) < h,
      );
    while (top >= h && overlaps()) top -= h;
    if (overlaps()) top = Math.min(c.height - h, b);
    tags.push([left, top, w]);
    ctx.fillRect(left, top, w, h);
    ctx.fillStyle = "#071522";
    ctx.fillText(tag, left + 5 * scale, top + h - 5 * scale, w - 10 * scale);
  }
}
function paint() {
  if (!base) return;
  const w = c.width,
    h = c.height;
  ctx.drawImage(base, 0, 0, w, h);
  if (page !== "lab") {
    display(previewRows[frame] || []);
    if (!previewRows[frame]) {
      $("count").textContent = "—";
      $("empty").textContent = "Start tracking to analyze this frame.";
    }
    return;
  }
  const length = Math.round((src.fps * Math.max(0, ...durations())) / 1000);
  if (draft || rect) {
    const [x, y, r, b] = draft || rect,
      box = [x * w, y * h, (r - x) * w, (b - y) * h];
    ctx.fillStyle =
      $("preview").checked && frame >= start && frame < start + length
        ? "#787878"
        : "#ffc35335";
    ctx.fillRect(...box);
    ctx.strokeStyle = "#ffc353";
    ctx.lineWidth = Math.max(3, (2 * w) / Math.max(1, c.clientWidth));
    ctx.strokeRect(...box);
  }
  if (anchors[frame]) {
    const [x, y] = anchors[frame];
    ctx.beginPath();
    ctx.arc(
      x * w,
      y * h,
      Math.max(8, (5 * w) / Math.max(1, c.clientWidth)),
      0,
      2 * Math.PI,
    );
    ctx.fillStyle = "#39f6bc";
    ctx.fill();
    ctx.strokeStyle = "#082d27";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  $("detail").textContent =
    "Mask starts at F" +
    start +
    " · Preview " +
    length +
    " frames · " +
    Object.keys(anchors).length +
    " target marks";
}
async function seek(n, { preview = false, id = ++revision } = {}) {
  if (!src) return;
  frame = Math.min(src.count - 1, Math.max(0, n));
  clock();
  let im;
  try {
    im = host
      ? await (preview
          ? host.previewFrame(src.source)
          : host.frame(src.source, frame))
      : await image("/frame/" + src.source + "/" + frame);
  } catch (error) {
    // A previous preview/seek may finish after a tap on Play or a source change.
    if (id !== revision) return;
    throw error;
  }
  if (id !== revision) return;
  base = im;
  resize(im);
  paint();
}
function releasePause() {
  resumeClip?.();
  resumeClip = null;
  document.body.classList.remove("paused");
}
function stop() {
  token++;
  releasePause();
  revision++;
  active = false;
  document.body.classList.remove("playing");
  $("record").disabled = true;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (stream) {
    $("camera").srcObject = null;
    bodyHistory.clear();
    ctx.clearRect(0, 0, c.width, c.height);
    display([]);
  }
  stream = null;
  if (session) {
    api("/stop", { session }).catch(fail);
    session = null;
  }
  if (recorder?.state === "recording") recorder.stop();
  $("play").textContent = page === "lab" ? "▶ Preview" : "▶ Start tracking";
  $("status").textContent = "Paused";
  if (page === "live") $("speed").textContent = "—";
}
async function play() {
  if (active) {
    if (!src || page !== "live") {
      stop();
      return;
    }
    // Keep the model and video decoder alive while the file is paused.
    active = false;
    document.body.classList.replace("playing", "paused");
    $("play").textContent = "▶ Resume";
    $("status").textContent = "Paused";
    $("speed").textContent = "—";
    $("record").disabled = true;
    if (recorder?.state === "recording") recorder.stop();
    return;
  }
  notice();
  active = true;
  if (session && src && page === "live") {
    releasePause();
    document.body.classList.add("playing");
    $("play").textContent = "Ⅱ Pause";
    $("status").textContent = "Resuming…";
    drive();
    return;
  }
  const selection =
    focusId == null
      ? null
      : previewRows[frame]?.find((row) => row.id === focusId);
  clearHistory();
  if (selection && page === "live" && src && frame < src.count - 1)
    pendingFocus = { index: frame, object: selection };
  document.body.classList.add("playing");
  drive();
  flash();
  const id = ++token;
  revision++;
  if (host && src) host.prime(src.source);
  $("play").textContent = src ? "Ⅱ  Pause" : "■ Stop camera";
  $("status").textContent = page === "lab" ? "Preview" : "Starting engine…";
  if (
    src &&
    (frame >= src.count - 1 ||
      ($("status").dataset.fresh === "true" && page === "live"))
  )
    frame = 0;
  $("status").dataset.fresh = "false";
  try {
    if (page === "lab") {
      while (id === token && frame < src.count - 1) {
        await seek(frame + 1);
        await wait(1000 / src.fps);
      }
    } else {
      resetPhotos();
      const cameraFrame = document.createElement("canvas");
      const cam = $("camera"),
        buf = document.createElement("canvas");
      if (!src) {
        $("status").textContent = "Waiting for camera access…";
        if (!navigator.mediaDevices?.getUserMedia)
          throw Error(
            "Camera unavailable. Use HTTPS or localhost in a camera-enabled browser.",
          );
        const input = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 800 }, facingMode: { ideal: facing } },
          audio: false,
        });
        if (id !== token) {
          input.getTracks().forEach((t) => t.stop());
          return;
        }
        stream = input;
        facing = input.getVideoTracks()[0].getSettings?.().facingMode || facing;
        input.getVideoTracks()[0].onended = () => {
          if (id !== token) return;
          stop();
          notice("Camera disconnected. Reconnect it and start tracking again.");
        };
        cam.srcObject = input;
        await cam.play();
        if (id !== token) return;
        resize(cam);
        cameraFrame.width = buf.width = c.width;
        cameraFrame.height = buf.height = c.height;
      }
      motionRows.clear();
      session = crypto.randomUUID();
      const opts = { ...options(), session, offset: src ? frame : 0 };
      let last = 0,
        avg = 0;
      while (id === token) {
        if (!active) {
          await new Promise((resolve) => (resumeClip = resolve));
          if (id !== token) break;
          last = 0;
        }
        const t = performance.now();
        if (!src) {
          // Mobile camera dimensions can change during rotation.
          if (
            cam.videoWidth &&
            cam.videoHeight &&
            (buf.width !== cam.videoWidth || buf.height !== cam.videoHeight)
          ) {
            resize(cam);
            cameraFrame.width = buf.width = c.width;
            cameraFrame.height = buf.height = c.height;
            bodyHistory.clear();
            historyById.clear();
          }
          buf.getContext("2d").drawImage(cam, 0, 0);
          opts.image = host
            ? buf
            : buf.toDataURL("image/jpeg", 0.9).split(",")[1];
        }
        opts.pose = $("pose").checked;
        const data = await api("/next", opts);
        if (id !== token || data.done) break;
        if (!last) showProcessor(data.device);
        const im =
          data.canvas ||
          (data.image
            ? await image("data:image/jpeg;base64," + data.image)
            : buf);
        if (id !== token) break;
        if (!active) {
          await new Promise((resolve) => (resumeClip = resolve));
          if (id !== token) break;
          last = 0;
        }
        if (c.width !== im.width || c.height !== im.height) resize(im);
        ctx.drawImage(im, 0, 0);
        data.rows = Photos.stabilize(labelMemory, data.rows, data.index - 1);
        trackBody(data.rows, data.index - 1);
        if (src) {
          base = im;
          previewRows[data.index - 1] = data.rows;
        }
        restoreFocus(data.rows, data.index - 1);
        sample(data.rows, data.index);
        frame = data.index - 1;
        // The webcam capture buffer is reused for the next request. Keep the
        // last displayed frame separate until its detections are replaced.
        if (!src) cameraFrame.getContext("2d").drawImage(im, 0, 0);
        display(data.rows, src ? im : cameraFrame);
        if (recorder?.state === "recording") recorder.logPose(data.rows);
        collectPhotos(data.rows, im, frame);
        $("record").disabled = false;
        clock();
        $("status").textContent = "Tracking · " + opts.tracker;
        const now = performance.now();
        if (last) {
          avg = avg ? 0.8 * avg + 0.2 * (now - last) : now - last;
          $("speed").textContent = (1000 / avg).toFixed(1);
        }
        last = now;
        if (src) await wait(Math.max(0, 1000 / src.fps - (now - t)));
        else if (host) await wait(0);
      }
    }
  } catch (e) {
    if (id === token) fail(e);
  }
  if (id === token) {
    stop();
    $("status").textContent = "Stopped";
  }
}
function setMode(m) {
  origin = null;
  if (draft) {
    draft = null;
    if (page === "lab") paint();
  }
  mode = m;
  c.classList.toggle("editing", Boolean(m));
  $("editHint").hidden = !m;
  $("editText").textContent =
    m === "mark"
      ? "Tap the center of the target"
      : "Drag or tap two opposite corners";
  if (m) $("screen").scrollIntoView({ block: "center" });
  c.style.cursor = m ? "crosshair" : "default";
  for (const id of ["draw", "mark"]) $(id).classList.toggle("active", m === id);
  $("status").textContent =
    m === "draw" ? "Drawing mask" : m === "mark" ? "Marking target" : "Preview";
}
function points() {
  $("points").replaceChildren();
  const end = Math.min(
    src.count - 1,
    start +
      Math.round((src.fps * Math.max(...durations(), 0)) / 1000) +
      Math.round(src.fps),
  );
  for (const i of [
    ...new Set([
      start - 1,
      start + Math.round(src.fps / 2),
      start + Math.round(src.fps),
      end,
    ]),
  ].sort((a, b) => a - b)) {
    if (i >= src.count) continue;
    const b = document.createElement("button");
    b.textContent = (anchors[i] ? "✓ " : "") + "F" + i;
    b.onclick = () => {
      stop();
      setMode("mark");
      seek(i).catch(fail);
    };
    $("points").append(b);
  }
  paint();
}
function pos(e) {
  const box = c.getBoundingClientRect();
  // Exclude any letterboxing from the normalized video coordinates.
  const scale = Math.min(box.width / c.width, box.height / c.height);
  const w = scale * c.width,
    h = scale * c.height;
  return [
    (e.clientX - box.left - (box.width - w) / 2) / w,
    (e.clientY - box.top - (box.height - h) / 2) / h,
  ].map((x) => Math.min(1, Math.max(0, x)));
}
// A scroll beginning over the video must not select an object.
c.onclick = (e) => {
  if (page === "live" && src && !active) {
    const [x, y] = pos(e);
    const hit = previewRows[frame]?.find(
      ({ box: [l, t, r, b] }) =>
        x * c.width >= l &&
        x * c.width <= r &&
        y * c.height >= t &&
        y * c.height <= b,
    );
    if (hit?.id != null) selectObject(hit.id);
    else if (focusId != null) selectObject(focusId);
    return;
  }
};
c.onpointerdown = (e) => {
  if (page !== "lab" || !mode || !e.isPrimary) return;
  stop();
  c.setPointerCapture(e.pointerId);
  if (mode === "mark") {
    anchors[frame] = pos(e);
    points();
    setMode("");
  } else if (!origin) origin = pos(e);
};
c.onpointermove = (e) => {
  if (!origin) return;
  const [x, y] = pos(e),
    [u, v] = origin;
  draft = [Math.min(x, u), Math.min(y, v), Math.max(x, u), Math.max(y, v)];
  paint();
};
c.onpointerup = (e) => {
  if (!origin) return;
  const [x, y] = pos(e);
  if (
    Math.abs(x - origin[0]) * c.width < 3 ||
    Math.abs(y - origin[1]) * c.height < 3
  ) {
    $("editText").textContent = "Tap the opposite corner";
    $("status").textContent = "Drawing mask";
    return;
  }
  c.onpointermove(e);
  rect = draft;
  setMode("");
};
c.onpointercancel = () => {
  if (mode) setMode("");
};
$("cancelEdit").onclick = () => setMode("");
async function choose() {
  stop();
  notice();
  setMode("");
  base = null;
  previewRows = [];
  motionRows.clear();
  clearHistory();
  $("speed").textContent = "—";
  src = state.sources[$("source").value];
  showProcessor();
  resetPhotos();
  ctx.clearRect(0, 0, c.width, c.height);
  $("toLab").hidden = !src;
  $("play").disabled = false;
  $("timeline").hidden = !src;
  $("transport").classList.toggle("webcam", !src);
  $("flipCamera").hidden = !!src;
  $("screen").classList.toggle("webcam", !src);
  if (!src) {
    frame = 0;
    c.width = 768;
    c.height = 500;
    ctx.fillStyle = "white";
    ctx.font = "bold 32px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("Start tracking to use your camera", c.width / 2, 258);
    ctx.textAlign = "start";
    display([]);
    clock();
    return;
  }
  $("seek").max = src.count - 1;
  start = src.start || Math.max(1, Math.floor(src.count / 4));
  anchors = structuredClone(src.anchors || {});
  rect = src.rect;
  if (page === "lab") {
    const saved = drafts.get(src.source);
    if (saved) ({ rect, start, anchors } = saved);
    points();
    await seek(start - 1);
    return;
  }
  $("status").textContent = host ? "Opening preview…" : "Analyzing preview…";
  $("status").dataset.fresh = "true";
  display([]);
  const job = ++revision;
  const current = () => job === revision && page === "live" && !active && src;
  const slow = setTimeout(() => {
    if (current()) $("status").textContent = "Tap Start tracking";
  }, 6500);
  try {
    await seek(0, { preview: true, id: job });
    if (!current()) return;
    const opts = options();
    if (host) {
      opts.image = base;
      $("status").textContent = "Ready to track";
    }
    const result = await api("/preview", opts);
    if (!current()) return;
    showProcessor(result.device);
    const previewLabels = new Map();
    previewRows = result.frames.map((rows, i) => {
      const visible = Photos.stabilize(previewLabels, rows, i);
      trackBody(visible, i);
      return visible;
    });
    const index = previewRows.length - 1;
    if (index === 0) paint();
    else await seek(index, { id: job });
    if (!current()) return;
    $("status").textContent = "Preview · " + $("tracker").value;
    if (
      !active &&
      page === "live" &&
      frame === index &&
      !previewRows[index]?.length
    )
      $("empty").textContent =
        "No tracks yet. Start playback to check later frames.";
  } catch (e) {
    if (!current()) return;
    $("status").textContent = base ? "Original frame" : "Tap Start tracking";
    if (!host || base) notice("Preview unavailable. " + e.message);
  } finally {
    clearTimeout(slow);
  }
}
async function navigate(p) {
  stop();
  notice();
  if (page === "lab" && src) drafts.set(src.source, { start, rect, anchors });
  const last = page;
  page = p;
  document.body.dataset.view = p;
  if (last !== page) drive();
  $("resolution").hidden = $("trackTools").hidden = p !== "live";
  $("performance").hidden = p !== "live";
  $("poseBar").hidden = true;
  $("tune").hidden = p === "runs";
  $("replaySteps").hidden = true;
  $("sources").hidden = p === "runs";
  window.scrollTo(0, 0);
  movie.pause();
  setMode("");
  const runs = p === "runs";
  document.querySelectorAll("nav button").forEach((b) => {
    b.classList.toggle("on", b.dataset.page === p);
    b.setAttribute("aria-current", b.dataset.page === p ? "page" : "false");
  });
  slide();
  if (!quiet()) {
    document.querySelector(".layout").animate(
      [
        { transform: "translateY(10px)", opacity: 0.5 },
        { transform: "translateY(0)", opacity: 1 },
      ],
      { duration: 320, easing: "ease-out" },
    );
  }
  $("title").textContent = {
    live: "Live studio",
    lab: "Occlusion lab",
    runs: "Replays",
  }[p];
  $("purpose").textContent = {
    live: host
      ? "Track traffic and body movement. Videos stay in this browser."
      : "Follow objects and their IDs in a video or webcam feed.",
    lab: "Hide an object briefly and test whether it keeps its ID.",
    runs: "Compare both trackers before and after an obstruction.",
  }[p];
  for (const id of ["source", "upload", "transport", "canvas"])
    $(id).hidden = runs;
  for (const id of ["movie", "runs", "history"]) $(id).hidden = !runs;
  $("review").pause();
  $("recording").hidden = p !== "live" || !$("review").hasAttribute("src");
  $("live").hidden =
    $("engineLabel").hidden =
    $("record").hidden =
      p !== "live";
  $("lab").hidden = p !== "lab";
  $("toLab").hidden = !state.sources[$("source").value];
  if (p === "lab" && $("source").value === "camera")
    $("source").value = Object.keys(state.sources)[0] ?? "";
  updateSource();
  if (runs) {
    state = await api("/state");
    setupProcessors();
    $("history").replaceChildren(
      ...state.runs.map(
        (k) =>
          new Option(
            state.sources[k]?.name ||
              k.replace(
                /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-.*$/,
                "$3/$2/$1 · $4:$5:$6",
              ),
            k,
          ),
      ),
    );
    if (runKey && state.runs.includes(runKey)) $("history").value = runKey;
    await replay();
  } else await choose();
}
async function replay() {
  runKey = $("history").value;
  if (!runKey) {
    notice("Run an experiment in the lab first.");
    return;
  }
  const key = runKey;
  const loaded = await api("/runs/" + key + "/experiment.json");
  if (key !== runKey || page !== "runs") return;
  results = loaded;
  const replayName =
    state.sources[loaded.config.source]?.name ?? loaded.config.name;
  $("history").selectedOptions[0].textContent =
    replayName +
    (state.sources[key]
      ? ""
      : " · " + key.slice(9, 11) + ":" + key.slice(11, 13));
  const cfg = results.config;
  $("status").textContent = "Synchronized";
  $("replaySteps").hidden = false;
  $("spec").textContent =
    cfg.count + " frames / " + cfg.fps.toFixed(1) + " fps";
  $("meta").textContent =
    "YOLO26" +
    cfg.model +
    " · " +
    cfg.device.toUpperCase() +
    " · Mask from F" +
    cfg.start;
  $("scores").replaceChildren();
  currentMs = null;
  results.results.forEach((r, i) => {
    const button = document.createElement("button");
    const recovered = r.masked.status === "recovered";
    const verdict = recovered
      ? "Same ID"
      : r.masked.status === "changed"
        ? "New ID"
        : r.masked.status;
    button.innerHTML =
      "<b>" +
      ({
        Ultra: "Ultralytics",
        Byte: "ByteTrack",
        Motion: "Motion",
        Overlap: "Overlap",
      }[r.tracker] || "Tracker") +
      "</b><small>" +
      r.duration +
      " ms</small><span>" +
      verdict +
      "</span>";
    button.className = recovered ? "kept" : "checkId";
    button.onclick = () => showRow(i);
    $("scores").append(button);
  });
  showRow(
    Math.max(
      0,
      results.results.findIndex((r) => r.masked.status === "changed"),
    ),
  );
}
function showRow(i) {
  const r = results.results[i],
    cfg = results.config,
    path = "/runs/" + runKey + "/";
  [...$("scores").children].forEach((b, k) =>
    b.classList.toggle("active", k === i),
  );
  const description = (o) =>
    o.status === "recovered" ? "ID recovered in " + o.ms + " ms" : o.status;
  $("resultNote").textContent =
    "Original · " +
    description(r.clean) +
    " / Masked · " +
    description(r.masked) +
    ". " +
    (r.divergence != null
      ? "First difference at frame " + r.divergence + "."
      : "Showing the start of the mask.");
  const t = (r.divergence ?? cfg.start) / cfg.fps;
  flash();
  movie.pause();
  if (currentMs !== r.duration) {
    movie.onloadedmetadata = () => (movie.currentTime = t);
    movie.src = host
      ? host.link(runKey, r.duration + ".mp4")
      : path + r.duration + ".mp4";
    currentMs = r.duration;
  } else movie.currentTime = t;
  $("links").innerHTML =
    '<a target="_blank" href="' +
    path +
    'report.html">Report ↗</a>' +
    [
      "summary.csv",
      "experiment.json",
      "tracks.json",
      r.duration + ".mp4",
      "bundle.zip",
    ]
      .map(
        (f, k) =>
          '<a download href="' +
          "/download/" +
          runKey +
          "/" +
          f +
          '">' +
          ["CSV", "Settings", "Tracks", "Video", "Full ZIP"][k] +
          "</a>",
      )
      .join("");
  if (host) {
    for (const a of $("links").querySelectorAll("a")) {
      const filename = a.pathname.split("/").pop();
      a.href = host.link(runKey, filename);
      if (a.hasAttribute("download"))
        a.download = "Occluvane-" + runKey + "-" + filename;
    }
  }
}
async function monitor() {
  $("run").disabled = true;
  document.body.classList.add("testing");
  try {
    for (;;) {
      const j = await api("/job");
      if (j.status === "error") throw Error(j.stage);
      if (j.status === "ready") {
        runKey = j.key;
        await navigate("runs");
        return;
      }
      $("run").textContent = j.stage + " …";
      await wait(650);
    }
  } finally {
    $("run").disabled = false;
    $("run").textContent = "Run both trackers →";
    document.body.classList.remove("testing");
  }
}
$("run").onclick = async () => {
  stop();
  notice();
  try {
    if (
      start +
        Math.round((src.fps * Math.max(...durations(), 0)) / 1000) +
        Math.round(src.fps) >
      src.count
    )
      throw Error(
        "Choose an earlier start. Leave a full second after the obstruction.",
      );
    if (origin) throw Error("Finish drawing the mask first.");
    if (!rect) throw Error("Draw the mask first.");
    if (!durations().length) throw Error("Select at least one duration.");
    $("run").disabled = true;
    await api("/run", {
      ...options(),
      start,
      rect,
      anchors,
      durations: durations(),
    });
    await monitor();
  } catch (e) {
    $("run").disabled = false;
    fail(e);
  }
};
$("record").onclick = () => {
  if (recorder?.state === "recording") {
    recorder.stop();
    return;
  }
  if (!active) {
    notice("Start tracking before recording.");
    return;
  }
  try {
    const chunks = [];
    if (!window.MediaRecorder || !c.captureStream)
      throw Error("Canvas recording is unavailable in this browser.");
    const capture = c.captureStream(30);
    const type = [
      "video/mp4;codecs=avc1.42E01E",
      "video/mp4",
      "video/webm;codecs=vp8",
      "video/webm",
    ].find((t) => MediaRecorder.isTypeSupported(t));
    const release = () => capture.getTracks().forEach((track) => track.stop());
    try {
      const rec = new MediaRecorder(capture, type ? { mimeType: type } : {});
      const recorded = [];
      let startTime,
        sampleNumber = 0;
      const video = {
        name: src?.name ?? "Webcam",
        width: c.width,
        height: c.height,
      };
      rec.logPose = (rows) => {
        const index = sampleNumber++;
        if (!$("pose").checked) return;
        const sample = BodyPose.motionFrame(
          rows,
          index,
          (performance.now() - startTime) / 1000,
        );
        if (sample) recorded.push(sample);
      };
      recorder = rec;
      rec.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      rec.onerror = (e) => notice(e.error?.message || "Recording failed.");
      rec.onstop = () => {
        release();
        if (rec !== recorder) return;
        $("record").classList.remove("recording");
        $("record").textContent = "● Record overlay";
        if (!chunks.length)
          return notice(
            "No frames recorded. Let tracking start before recording.",
          );
        const mime = chunks[0].type || rec.mimeType;
        const a = $("saveRecording");
        if (a.hasAttribute("href")) URL.revokeObjectURL(a.href);
        a.href = URL.createObjectURL(new Blob(chunks, { type: mime }));
        a.download =
          "Occluvane-" + Date.now() + (mime.includes("mp4") ? ".mp4" : ".webm");
        const motion = $("recordedMotion");
        if (motion.hasAttribute("href")) {
          URL.revokeObjectURL(motion.href);
          motion.removeAttribute("href");
        }
        motion.hidden = !recorded.length;
        if (recorded.length) {
          motion.download = a.download.replace(/\.(mp4|webm)$/, "-motion.json");
          motion.href = URL.createObjectURL(
            BodyPose.motionBlob(video, recorded),
          );
          recorded.length = 0;
        }
        $("review").src = a.href;
        $("recording").hidden = page !== "live";
        a.textContent =
          "Download recording · " +
          (chunks.reduce((sum, x) => sum + x.size, 0) / 1024).toFixed(0) +
          " KB";
      };
      startTime = performance.now();
      rec.start();
      $("record").classList.add("recording");
      $("record").textContent = "■ Finish recording";
      $("review").pause();
    } catch (e) {
      release();
      throw e;
    }
  } catch (e) {
    fail(e);
  }
};
const sceneNotes = {
  highway: [
    "Track cars and trucks on a divided highway.",
    "Hide the receding car and compare its ID.",
  ],
  scene0: [
    "Follow several people crossing a courtyard.",
    "Test the target among other pedestrians.",
  ],
  scene20: [
    "Follow a pedestrian along the walkway.",
    "Check whether the walker keeps the same ID.",
  ],
  scene40: [
    "Follow a person changing direction.",
    "Test ID recovery during a turn.",
  ],
  camera: ["Use your camera when you start tracking."],
};
const sourceName = (key) =>
  key === "camera" ? "Webcam" : (state.sources[key]?.name ?? "Video");
function updateSource() {
  const current = $("source").value;
  $("sampleHint").hidden =
    page === "runs" ||
    current === "camera" ||
    !Object.hasOwn(sceneNotes, current);
  $("sourceLabel").textContent = sourceName(current);
  $("source").title = "Choose video · " + sourceName(current);
  $("source").setAttribute(
    "aria-label",
    "Video source · " + sourceName(current),
  );
}
function changeSource(key) {
  if (page === "lab" && src) drafts.set(src.source, { start, rect, anchors });
  $("source").value = key;
  updateSource();
  return choose();
}
function sourceCard(key) {
  const item = state.sources[key];
  const button = document.createElement("button");
  button.className = "sourceCard";
  button.value = key;
  button.setAttribute("aria-pressed", String(key === $("source").value));
  const picture = document.createElement("span");
  picture.className = "scenePicture";
  if (item) {
    const img = document.createElement("img");
    img.alt = "";
    img.loading = "lazy";
    img.src = host
      ? host.thumbnail(key)
      : "/thumbnail/" + encodeURIComponent(key);
    picture.append(img);
  } else {
    picture.innerHTML =
      '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="2" y="5" width="13" height="14" rx="3"/><path d="M15 10l7-4v12l-7-4z"/></svg>';
  }
  const words = document.createElement("span");
  const name = document.createElement("strong");
  name.textContent = sourceName(key);
  const note = document.createElement("small");
  const duration = item ? +(item.count / item.fps).toFixed(1) + " s" : "";
  const lab = page === "lab";
  const description =
    sceneNotes[key]?.[lab ? 1 : 0] ??
    (lab
      ? "Mark a target and draw your mask."
      : item.width +
        " × " +
        item.height +
        " · " +
        +item.fps.toFixed(1) +
        " fps");
  note.textContent = (item ? duration + " · " : "") + description;
  words.append(name, note);
  button.append(picture, words);
  button.onclick = () => {
    $("sourcePicker").close();
    if (key !== $("source").value) changeSource(key).catch(fail);
  };
  return button;
}
function uploadCard(key) {
  const row = document.createElement("div");
  row.className = "uploadRow";
  const video = sourceCard(key);
  row.append(video);
  const actions = [
    ["Rename", "M4 16L16 4a2.8 2.8 0 0 1 4 4L8 20l-5 1zM14 6l4 4"],
    ["Delete", "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7"],
  ];
  for (const [action, path] of actions) {
    const button = document.createElement("button");
    button.className = action === "Delete" ? "deleteAction" : "renameAction";
    button.title = action + " " + sourceName(key);
    button.setAttribute("aria-label", button.title);
    button.innerHTML =
      '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="' +
      path +
      '"/></svg>';
    button.onclick = () => manageUpload(key, action);
    row.append(button);
  }
  return row;
}
const editor = $("manageVideo");
function manageUpload(key, action) {
  const removing = action === "Delete";
  const name = sourceName(key);
  editor.dataset.key = key;
  editor.dataset.action = action;
  $("manageTitle").textContent = action + " video" + (removing ? "?" : "");
  $("manageNote").textContent = removing
    ? "Permanently delete “" +
      name +
      "” and its duplicate copies from My videos? Your original file and saved replays will stay intact."
    : "Change how this video appears in Occluvane. Your original filename stays the same.";
  $("nameField").hidden = removing;
  $("videoName").disabled = removing;
  $("videoName").value = name;
  $("confirmVideo").textContent = removing ? "Delete video" : "Save name";
  $("confirmVideo").classList.toggle("danger", removing);
  $("manageError").textContent = "";
  editor.showModal();
  if (removing) $("cancelVideo").focus();
  else {
    $("videoName").focus();
    $("videoName").select();
  }
}
$("videoName").oninput = () => {
  $("manageError").textContent = "";
};
$("cancelVideo").onclick = () => editor.close();
editor.oncancel = (e) => {
  if ($("confirmVideo").disabled) e.preventDefault();
};
$("manageForm").onsubmit = async (e) => {
  e.preventDefault();
  if ($("confirmVideo").disabled) return;
  const key = editor.dataset.key,
    removing = editor.dataset.action === "Delete";
  const previous = sourceName(key);
  const current = key === $("source").value;
  $("confirmVideo").disabled = $("cancelVideo").disabled = true;
  $("manageError").textContent = "";
  try {
    if (removing) {
      if (current) stop();
      await api("/videos/delete", { source: key });
      delete state.sources[key];
      drafts.delete(key);
      if (current) {
        $("source").value = Object.keys(state.sources)[0] ?? "camera";
        updateSource();
        choose().catch(fail);
      }
    } else {
      const item = await api("/videos/rename", {
        source: key,
        name: $("videoName").value,
      });
      state.sources[key] = item;
      if (current) {
        src = item;
        updateSource();
      }
    }
    editor.close();
    renderPicker();
    $("libraryStatus").textContent = removing
      ? "Deleted “" + previous + "”."
      : "Renamed to “" + sourceName(key) + "”.";
    if (!removing) {
      const row = Array.from($("uploadedVideos").children).find(
        (r) => r.firstElementChild.value === key,
      );
      row?.querySelector(".renameAction")?.focus();
    } else $("sourcePicker").querySelector(".close").focus();
  } catch (error) {
    $("manageError").textContent = error.message;
  } finally {
    $("confirmVideo").disabled = $("cancelVideo").disabled = false;
  }
};

function renderPicker() {
  const keys = Object.keys(state.sources);
  const tests = keys.filter((key) => key.startsWith("scene"));
  const uploads = keys.filter((key) => key.startsWith("clip")).reverse();
  const primary = keys.filter((key) => key === "highway");
  if (page === "live") primary.push("camera");
  $("primaryVideos").replaceChildren(...primary.map(sourceCard));
  $("uploadedVideos").replaceChildren(...uploads.map(uploadCard));
  $("myVideos").hidden = !uploads.length;
  $("pedestrianTests").hidden = !tests.length;
  $("pedestrianTests").open =
    page === "lab" || tests.includes($("source").value);
  $("testVideos").replaceChildren(...tests.map(sourceCard));
  $("pickerHint").textContent =
    page === "lab"
      ? "Choose a video to test how well IDs survive an obstruction."
      : "Pick a demo, a saved video or your webcam.";
}
$("source").onclick = () => {
  $("libraryStatus").textContent = "";
  renderPicker();
  $("sourcePicker").showModal();
  $("sourcePicker").scrollTop = 0;
};
$("pickerImport").onclick = () => {
  $("sourcePicker").close();
  $("file").click();
};

const importDialog = $("importProgress");
let conversion;
function reportImport(text) {
  $("importStatus").textContent = text;
  $("cancelImport").hidden =
    !conversion || text === "Checking converted video…";
}
$("cancelImport").onclick = () => conversion?.abort();
importDialog.oncancel = (e) => {
  e.preventDefault();
  if (!$("cancelImport").hidden) conversion?.abort();
};
async function importFiles(files) {
  if (importDialog.open) return;
  if ($("sourcePicker").open) $("sourcePicker").close();
  const file = files[0];
  if (!state)
    return notice("The studio is still loading. Try again in a moment.");
  if (files.length !== 1) return notice("Import one video at a time.");
  if (!file.size || file.size > 256 * 1024 ** 2)
    return notice("Choose a nonempty video up to 256 MB.");
  if (document.body.classList.contains("testing"))
    return notice("Wait for the experiment to finish before importing.");
  if (recorder?.state === "recording")
    return notice("Finish recording before importing a video.");
  notice();
  stop();
  movie.pause();
  $("upload").disabled = true;
  $("importName").textContent = file.name;
  reportImport("Checking video…");
  importDialog.showModal();
  try {
    conversion = host ? new AbortController() : null;
    const s = host
      ? await host.api("/upload", file, reportImport, conversion.signal)
      : await api("/upload", file);
    state.sources[s.source] = s;
    importDialog.close();
    if (page === "runs") {
      $("source").value = s.source;
      await navigate("live");
    } else await changeSource(s.source);
  } catch (e) {
    importDialog.close();
    if (e.name !== "AbortError") fail(e);
  } finally {
    conversion = null;
    $("upload").disabled = false;
  }
}
$("sampleHint").onclick = () => $("upload").click();
$("upload").onclick = () => $("file").click();
$("file").onchange = (event) => {
  const files = Array.from(event.target.files);
  event.target.value = "";
  if (files.length) importFiles(files);
};
const dropHint = $("dropHint");
function fileDrag(e) {
  return Array.from(e.dataTransfer?.types || []).includes("Files");
}
function canDrop() {
  return (
    !document.querySelector("dialog[open]:not(#sourcePicker)") &&
    !$("upload").disabled &&
    !document.body.classList.contains("expandedView")
  );
}
let dragDepth = 0;
function clearDrop() {
  dragDepth = 0;
  dropHint.hidden = true;
}
window.addEventListener("dragenter", (e) => {
  if (!fileDrag(e)) return;
  e.preventDefault();
  dragDepth++;
  if (!canDrop()) return;
  const surface = $("sourcePicker").open ? $("sourcePicker") : document.body;
  if (dropHint.parentNode !== surface) surface.append(dropHint);
  dropHint.hidden = false;
});
window.addEventListener("dragover", (e) => {
  if (!fileDrag(e)) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = canDrop() ? "copy" : "none";
});
window.addEventListener("dragleave", () => {
  if (--dragDepth <= 0) clearDrop();
});
window.addEventListener("drop", (e) => {
  clearDrop();
  if (!fileDrag(e) && !e.dataTransfer?.files.length) return;
  e.preventDefault();
  if (canDrop()) importFiles(Array.from(e.dataTransfer.files));
});
window.addEventListener("dragend", clearDrop);
window.addEventListener("blur", clearDrop);
$("sourcePicker").addEventListener("close", clearDrop);
$("start").onclick = () => {
  stop();
  start = frame + 1;
  anchors = {};
  points();
  setMode("mark");
};
for (const id of ["draw", "mark"])
  $(id).onclick = () => {
    stop();
    setMode(id);
  };
$("preview").onchange = paint;
$("durations").onchange = points;
$("history").onchange = () => replay().catch(fail);

for (const id of ["device", "tracker", "model", "size"])
  $(id).onchange = () => {
    showProcessor();
    if (page === "live") choose().catch(fail);
  };
$("play").onclick = play;
$("flipCamera").onclick = async () => {
  if (src || page !== "live") return;
  if (recorder?.state === "recording") {
    notice("Finish recording before switching cameras.");
    return;
  }
  const wasActive = active;
  if (wasActive) stop();
  facing = facing === "user" ? "environment" : "user";
  $("status").textContent = facing === "user" ? "Front camera" : "Rear camera";
  if (wasActive) await play();
};
const screenBox = $("screen");
function expandScreen(open) {
  screenBox.classList.toggle("expanded", open);
  document.body.classList.toggle("expandedView", open);
  $("exitFull").hidden = !open;
  if (!active && src && base && page !== "runs") paint();
  if (open) $("exitFull").focus({ preventScroll: true });
  else $("full").focus({ preventScroll: true });
}
$("full").onclick = async () => {
  // A fixed viewport also works in phone browsers without element fullscreen.
  if (screenBox.requestFullscreen && document.fullscreenEnabled) {
    try {
      await screenBox.requestFullscreen();
    } catch {
      /* Keep the in-page viewer. */
    }
  }
  expandScreen(true);
};
$("exitFull").onclick = () => {
  if (document.fullscreenElement === screenBox)
    document.exitFullscreen().catch(fail);
  else expandScreen(false);
};
document.addEventListener("fullscreenchange", () => {
  if (
    screenBox.classList.contains("expanded") &&
    document.fullscreenElement !== screenBox
  )
    expandScreen(false);
});
function updateReplayFrame() {
  if (!results || page !== "runs") return;
  const { count, fps } = results.config;
  const i = Math.min(
    count - 1,
    Math.max(0, Math.round(movie.currentTime * fps)),
  );
  $("replayFrame").textContent = "Frame " + i + " / " + (count - 1);
  $("backFrame").disabled = i === 0;
  $("forwardFrame").disabled = i === count - 1;
}
function stepReplay(delta) {
  if (!results || page !== "runs") return;
  const { count, fps } = results.config;
  movie.pause();
  const i = Math.max(
    0,
    Math.min(count - 1, Math.round(movie.currentTime * fps) + delta),
  );
  movie.currentTime = i / fps;
  updateReplayFrame();
}
movie.addEventListener("timeupdate", updateReplayFrame);
movie.addEventListener("loadedmetadata", updateReplayFrame);
$("backFrame").onclick = () => stepReplay(-1);
$("forwardFrame").onclick = () => stepReplay(1);
function jump(n) {
  stop();
  $("status").dataset.fresh = "false";
  if (page === "live") {
    historyById.clear();
    bodyHistory.clear();
    $("speed").textContent = "—";
    $("status").textContent = previewRows[
      Math.max(0, Math.min(n, src.count - 1))
    ]
      ? "Analyzed frame"
      : "Original · Run to analyze";
  }
  seek(n).catch(fail);
}
$("prev").onclick = () => jump(frame - 1);
$("next").onclick = () => jump(frame + 1);
$("seek").oninput = (e) => jump(+e.target.value);
$("toLab").onclick = () => navigate("lab").catch(fail);
document
  .querySelectorAll("nav button")
  .forEach((b) => (b.onclick = () => navigate(b.dataset.page).catch(fail)));
window.onkeydown = (e) => {
  if (document.querySelector("dialog[open]")) return;
  if (e.key === "Escape" && screenBox.classList.contains("expanded")) {
    $("exitFull").click();
    return;
  }
  if (e.key === "q" && page !== "runs") stop();
  if (e.key === "Escape" && mode) setMode("");
  if (
    page === "runs" &&
    results &&
    ["ArrowLeft", "ArrowRight"].includes(e.key) &&
    e.target.tagName !== "SELECT"
  ) {
    e.preventDefault();
    stepReplay(e.key === "ArrowRight" ? 1 : -1);
  }
};
const quiet = () => !$("motion").checked;
function slide() {
  const tab = document.querySelector("nav .on");
  if (!tab) return;
  $("slider").style.width = tab.offsetWidth + "px";
  $("slider").style.left = tab.offsetLeft + "px";
}
const navObserver = new ResizeObserver(() => {
  // Commit the new tab bounds without animating from the old orientation.
  const slider = $("slider");
  slider.style.transition = "none";
  slide();
  void slider.offsetWidth;
  slider.style.removeProperty("transition");
});
navObserver.observe(document.querySelector("nav"));
new ResizeObserver(() => {
  if (!active && base && src && page !== "runs") paint();
}).observe(screenBox);
function drive() {
  if (quiet()) return;
  const car = $("drive");
  car.classList.remove("zoom");
  void car.offsetWidth;
  car.classList.add("zoom");
}
function flash() {
  if (quiet()) return;
  document.querySelector(".scan").animate(
    [
      { transform: "translateY(0)", opacity: 0 },
      { opacity: 0.95, offset: 0.18 },
      { transform: "translateY(540%)", opacity: 0 },
    ],
    { duration: 640, easing: "ease-out" },
  );
}
$("drive").onclick = drive;
movie.onplay = () => {
  document.body.classList.add("playing");
  drive();
};
movie.onpause = () => {
  if (page === "runs") document.body.classList.remove("playing");
};
$("guide").onclick = () => $("help").showModal();
$("tune").onclick = () => $("options").showModal();
document
  .querySelectorAll(".close,#done")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
$("motion").checked = !matchMedia("(prefers-reduced-motion: reduce)").matches;
$("motion").onchange = () => document.body.classList.toggle("quiet", quiet());
$("motion").onchange();
document.addEventListener("click", (e) => {
  const button = e.target.closest("button,a");
  if (!button || quiet() || button.id === "drive" || !e.detail) return;
  const bounds = button.getBoundingClientRect();
  const pulse = document.createElement("i");
  pulse.className = "ripple";
  pulse.style.left =
    (e.detail ? e.clientX - bounds.left : bounds.width / 2) + "px";
  pulse.style.top =
    (e.detail ? e.clientY - bounds.top : bounds.height / 2) + "px";
  button.append(pulse);
  setTimeout(() => pulse.remove(), 520);
});
$("pose").onchange = () => {
  if (active) return;
  if (src && base) {
    if (
      $("pose").checked &&
      $("status").dataset.fresh === "true" &&
      !previewRows[frame]?.some((o) => o.pose)
    )
      choose().catch(fail);
    else paint();
  } else if (!src) poseSummary([]);
};
$("trails").onchange = $("confidence").onchange = () => {
  if (!active && src && base && page === "live") paint();
};
window.onpagehide = stop;
(async () => {
  if (host) {
    $("model").value = "n";
    $("tracker").replaceChildren(
      new Option("Motion prediction", "Motion"),
      new Option("Box overlap", "Overlap"),
    );
    $("deviceHint").querySelector("span").textContent =
      "Videos and AI processing stay in this browser.";
  }
  state = await api("/state");
  setupProcessors();
  $("source").value = Object.keys(state.sources)[0] ?? "camera";
  $("upload").disabled = $("source").disabled = false;
  await navigate("live");
  drive();
  if (state.job.status === "running") await monitor();
})().catch(fail);
