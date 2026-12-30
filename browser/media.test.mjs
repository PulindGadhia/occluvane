import { test } from "node:test";
import assert from "node:assert/strict";
import { mediaReady, seekVideo, openVideo } from "./media.mjs";

function makeVideo() {
  return Object.assign(new EventTarget(), {
    readyState: 1,
    videoWidth: 1280,
    videoHeight: 720,
    currentTime: 0,
    seeking: false,
  });
}

test("a decoded mobile frame needs no loadeddata event", async () => {
  const video = makeVideo();
  const ready = mediaReady(video, false, 1500);
  video.readyState = 2;
  await ready;
});

test("a seek waits for a usable frame even if an event arrives early", async () => {
  const video = makeVideo();
  video.seeking = true;
  let done = false;
  const seek = seekVideo(video, 3).then(() => {
    done = true;
  });
  video.dispatchEvent(new Event("seeked"));
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(done, false);
  video.seeking = false;
  video.readyState = 3;
  video.dispatchEvent(new Event("canplay"));
  await seek;
  assert.equal(video.currentTime, 3);
});

test("timeouts, network errors and decoder failures have distinct messages", async () => {
  const video = makeVideo();
  await assert.rejects(mediaReady(video, false, 10), /timed out/);
  await assert.rejects(mediaReady(video, true, 10), /requested frame/);
  video.error = { code: 2 };
  await assert.rejects(mediaReady(video), /download failed/);
  video.error = { code: 3 };
  await assert.rejects(mediaReady(video), /could not decode/);
});

test("a tap requests muted inline playback synchronously and returns a paused video", async () => {
  const video = makeVideo();
  let playing = false;
  video.load = () => {};
  video.play = async () => {
    playing = true;
  };
  video.pause = () => {
    playing = false;
  };
  globalThis.document = { createElement: () => video };
  try {
    const opening = openVideo("/demo.mp4", true);
    assert.equal(playing && video.muted && video.playsInline, true);
    video.readyState = 2;
    video.dispatchEvent(new Event("canplay"));
    assert.equal(await opening, video);
    assert.equal(playing, false);
  } finally {
    delete globalThis.document;
  }
});
