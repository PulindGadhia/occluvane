import createCore from "./ffmpeg-core.js";
import { convert } from "./convert.mjs?v=2";

self.onmessage = async ({ data }) => {
  try {
    const core = await createCore();
    core.setProgress(({ progress }) => {
      if (progress > 0 && progress <= 1)
        self.postMessage({
          progress: Math.min(99, Math.round(progress * 100)),
        });
    });
    self.postMessage({ progress: 0 });
    const output = await convert(core, new Uint8Array(data));
    self.postMessage({ output }, [output.buffer]);
  } catch (err) {
    self.postMessage({
      error: err.message || "Video conversion failed. Try a shorter H.264 MP4.",
    });
  }
};
