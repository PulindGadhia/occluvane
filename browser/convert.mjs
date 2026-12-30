// Each import gets a disposable worker and a private, in-memory filesystem.
export async function convert(core, bytes) {
  const input = "input.video";
  const maxBytes = 256 * 1024 ** 2;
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
  if (stream.width * stream.height > 3840 * 2160)
    throw Error("Video resolution exceeds 4K. Use 3840 × 2160 or lower.");
  core.reset();
  // Read through EOF. A file that hits the byte limit is never saved as complete.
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
      "-fps_mode",
      "passthrough",
      "-vf",
      "pad=ceil(iw/2)*2:ceil(ih/2)*2",
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-preset",
      "veryfast",
      "-g",
      "30",
      "-crf",
      "20",
      "-threads",
      "1",
      "-fs",
      String(maxBytes),
      "result.mp4",
    )
  )
    throw Error(unreadable);
  if (core.FS.stat("result.mp4").size >= maxBytes)
    throw Error("Converted video reached 256 MB. Try a smaller H.264 MP4.");
  core.FS.unlink(input);
  return core.FS.readFile("result.mp4");
}
