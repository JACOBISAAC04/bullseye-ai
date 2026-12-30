
export const VIDEO_EXTENSIONS = [
  ".mp4", ".mov", ".avi", ".mkv"
];

export function validateVideoFile(file) {
  if (!file) return "Choose a video file.";

  const name = String(file.name || "").toLowerCase();

  if (!VIDEO_EXTENSIONS.some(
    (extension) => name.endsWith(extension)
  )) {
    return "Choose an MP4, MOV, AVI, or MKV video.";
  }

  if (!Number.isFinite(file.size) || file.size <= 0) {
    return "The selected video is empty.";
  }

  return "";
}

export function validAnalysisResponse(result) {
  return Boolean(
    result &&
    typeof result.job_id === "string" &&
    /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(
      result.job_id
    )
  );
}

export async function uploadShootingVideo(file) {
  const error = validateVideoFile(file);

  if (error) throw new Error(error);

  const form = new FormData();
  form.append("file", file, file.name);

  let response;

  try {
    response = await fetch("/video/analyze", {
      method: "POST",
      body: form
    });
  } catch {
    throw new Error(
      "Cannot reach the Bullseye analysis server. Check that it is running and try again."
    );
  }

  if (!response.ok) {
    if (response.status === 413) {
      throw new Error("The uploaded video exceeds the server size limit.");
    }

    if ([400, 415, 422].includes(response.status)) {
      throw new Error(
        "The server could not accept this video. Check its format and try again."
      );
    }

    if (response.status >= 500) {
      throw new Error(
        "The analysis server encountered an error. Please try again."
      );
    }

    throw new Error(`Video upload failed (HTTP ${response.status}).`);
  }

  let result;

  try {
    result = await response.json();
  } catch {
    throw new Error(
      `Invalid server response (HTTP ${response.status}).`
    );
  }

  

  if (!validAnalysisResponse(result)) {
    throw new Error(
      "The analysis server did not return a valid job ID."
    );
  }

  return result.job_id;
}
