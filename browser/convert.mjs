// Each import gets a disposable worker and a private, in-memory filesystem.
export async function convert(core, bytes) {
  const input = "input.video";
  const options = [
    "-v",
    "error",
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,mpegvideo,m4v,asf,flv,ogg,mxf,h264,hevc,dv,rm,nut,wtv,yuv4mpegpipe",
  ];
  const unreadable = "No readable video track. Try an unprotected H.264 MP4.";
  core.FS.writeFile(input, bytes);
  if (
    await core.ffprobe(
      ...options,
      "-select_streams",
      "V:0",
      "-show_entries",
      "stream=width,height,nb_frames",
      "-of",
      "json",
      "-o",
      "probe.json",
      input,
    )
  )
    throw Error(unreadable);
  const stream = JSON.parse(
    core.FS.readFile("probe.json", { encoding: "utf8" }),
  ).streams?.[0];
  if (!stream?.width || !stream.height) throw Error(unreadable);
  if (stream.width * stream.height > 3840 * 2160 || stream.nb_frames > 600)
    throw Error("Choose a clip with up to 600 frames at 4K or below.");
  core.reset();
  // The extra frame lets the caller detect overflow even on unindexed streams.
  if (
    await core.exec(
      "-xerror",
      ...options,
      "-i",
      input,
      "-map",
      "0:V:0",
      "-an",
      "-map_metadata",
      "-1",
      "-frames:v",
      "601",
      "-fps_mode",
      "passthrough",
      "-vf",
      "pad=ceil(iw/2)*2:ceil(ih/2)*2",
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-preset",
      "ultrafast",
      "-crf",
      "18",
      "-threads",
      "1",
      "-fs",
      "83886080",
      "result.mp4",
    )
  )
    throw Error(unreadable);
  if (core.FS.stat("result.mp4").size >= 80 * 1024 ** 2)
    throw Error("Converted video exceeds 80 MB. Try a shorter clip.");
  return core.FS.readFile("result.mp4");
}
