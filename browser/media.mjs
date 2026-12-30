// On phones a usable frame can be available without a loadeddata event.
// Check actual readiness on related events and periodically while waiting.
export function mediaReady(video, seeking = false, timeout = 18000) {
  const events = [
    "loadedmetadata",
    "loadeddata",
    "canplay",
    "seeked",
    "timeupdate",
    "error",
  ];
  return new Promise((resolve, reject) => {
    function finish(error) {
      clearTimeout(timer);
      clearInterval(poll);
      for (const event of events) video.removeEventListener(event, check);
      if (error) reject(error);
      else resolve();
    }
    function check() {
      if (video.error) {
        const message = {
          1: "Video loading was interrupted. Try again.",
          2: "Video download failed. Check your connection and try again.",
          3: "The browser could not decode this video.",
          4: "This video format is unavailable in this browser.",
        }[video.error.code];
        finish(Error(message || "Unable to read the video."));
      } else if (
        video.readyState >= 2 &&
        video.videoWidth &&
        video.videoHeight &&
        !video.seeking
      ) {
        finish();
      }
    }
    const timer = setTimeout(
      () =>
        finish(
          Error(
            seeking
              ? "The requested frame took too long to load. Try again."
              : "Video loading timed out. Check your connection and tap Start tracking.",
          ),
        ),
      timeout,
    );
    const poll = setInterval(check, 150);
    for (const event of events) video.addEventListener(event, check);
    check();
  });
}

export async function openVideo(src, fromTap = false) {
  const v = document.createElement("video");
  v.muted = v.defaultMuted = true;
  v.playsInline = true;
  v.preload = "auto";
  v.src = src;
  v.load();
  // Start decoding during the user's gesture on browsers that defer preload.
  // The studio controls frame timing, so don't let the hidden video run.
  if (fromTap)
    v.play()
      .then(() => v.pause())
      .catch(() => {});
  try {
    await mediaReady(v);
    v.pause();
    return v;
  } catch (error) {
    v.removeAttribute("src");
    v.load();
    throw error;
  }
}

export async function seekVideo(video, time) {
  if (Math.abs(video.currentTime - time) > 0.00001) video.currentTime = time;
  if (video.seeking || video.readyState < 2 || video.error)
    await mediaReady(video, true);
}
