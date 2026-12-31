import {
  validateVideoFile,
  validAnalysisResponse
} from "./upload.js";

export function readCsrfCookie(cookieString = "") {
  for (const part of String(cookieString).split(";")) {
    const [name, ...value] = part.trim().split("=");

    if (name === "bullseye_csrf") {
      try {
        return decodeURIComponent(value.join("="));
      } catch {
        return "";
      }
    }
  }

  return "";
}

export const INPUT_QUALITY_CODES = Object.freeze([
  "unreadable_video",
  "resolution_too_low",
  "frame_rate_too_low",
  "video_too_long"
]);

// Upload refusals from the analysis queue (HTTP 409 / 429 / 503).
export const JOB_LIMIT_CODES = Object.freeze([
  "job_in_progress",
  "daily_limit",
  "queue_full"
]);

function safeDetailMessage(body, codes) {
  const detail = body?.detail;
  if (
    !detail ||
    typeof detail !== "object" ||
    !codes.includes(detail.code) ||
    typeof detail.message !== "string" ||
    !detail.message.trim() ||
    detail.message.length > 500
  ) {
    return "";
  }
  return detail.message;
}

// Message from the server's input-quality rejection (HTTP 422), or "".
export function inputQualityMessage(body) {
  return safeDetailMessage(body, INPUT_QUALITY_CODES);
}

// Message from a queue/limit refusal (HTTP 409, 429, 503), or "".
export function jobLimitMessage(body) {
  return safeDetailMessage(body, JOB_LIMIT_CODES);
}

// User-facing message for a failed analysis job status, never empty.
export function failedAnalysisMessage(status) {
  const message = status?.error?.message;
  if (typeof message === "string" && message.trim() && message.length <= 500) {
    return message;
  }
  return "Analysis failed. Please try again later.";
}

function csrfToken(override) {
  if (typeof override === "string") {
    return override;
  }

  return readCsrfCookie(
    typeof document === "undefined" ? "" : document.cookie
  );
}

async function request(path, options = {}, protectedRequest = false, override) {
  if (typeof path !== "string" || !path.startsWith("/") || path.startsWith("//")) {
    throw new Error("Invalid API path.");
  }

  const headers = { ...(options.headers || {}) };

  if (protectedRequest) {
    const token = csrfToken(override);

    if (!token) {
      throw new Error("Security token missing. Sign in again.");
    }

    headers["x-bullseye-csrf"] = token;
  }

  let response;

  try {
    response = await fetch(path, {
      ...options,
      credentials: "same-origin",
      headers
    });
  } catch {
    throw new Error(
      "Cannot reach the Bullseye server. Check that it is running."
    );
  }

  if (!response.ok) {
    const isExport = path.endsWith("/vertical-video");
    if ((path === "/video/analyze" || isExport) && [409, 429, 503].includes(response.status)) {
      let body = null;
      try {
        body = await response.clone().json();
      } catch {
        // Fall through to the generic messages below.
      }
      const message = jobLimitMessage(body);
      if (message) {
        throw new Error(message);
      }
    }

    if (isExport && response.status === 404) {
      throw new Error("The 9:16 video is not available for this analysis.");
    }

    if (response.status === 401) {
      throw new Error("Session expired or sign-in required.");
    }

    if (response.status === 403) {
      throw new Error("Access denied or security verification failed.");
    }

    if (response.status === 413) {
      throw new Error("The uploaded video exceeds the server size limit.");
    }

    if (response.status === 429) {
      throw new Error("Too many requests. Please try again later.");
    }

    if (path === "/video/analyze" && response.status === 422) {
      let body = null;
      try {
        body = await response.json();
      } catch {
        // Fall through to the generic message.
      }
      throw new Error(
        inputQualityMessage(body) ||
        "The server could not accept this video. Check its format and try again."
      );
    }

    if (path === "/auth/register" && response.status === 400) {
      let detail = "";
      try {
        const body = await response.json();
        if (typeof body?.detail === "string") {
          detail = body.detail;
        }
      } catch {
        // Preserve a useful fallback if the server response is malformed.
      }

      if (detail === "Email already registered") {
        throw new Error(
          "This email already has an account. Choose Log in instead."
        );
      }

      throw new Error(
        "Account registration was rejected. Check your details and try again."
      );
    }

    throw new Error(`Request failed (HTTP ${response.status}).`);
  }

  try {
    return await response.json();
  } catch {
    throw new Error("Invalid response from the Bullseye server.");
  }
}

export function registerAccount(email, password, role) {
  if (!["player", "coach"].includes(role)) {
    throw new Error("Choose Player or Coach.");
  }

  return request("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, role })
  });
}

export function loginAccount(email, password) {
  return request("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password })
  });
}

export function currentAccount() {
  return request("/auth/me");
}

export function logoutAccount(token) {
  return request(
    "/auth/logout",
    { method: "POST" },
    true,
    token
  );
}

export function listCoachPlayers() {
  return request("/coach/players");
}

export function createCoachPlayer(name, token) {
  if (typeof name !== "string" || !name.trim()) {
    throw new Error("Enter a player name.");
  }

  return request(
    "/coach/players",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim() })
    },
    true,
    token
  );
}

export function listCoachPlayerJobs(playerId) {
  if (typeof playerId !== "string" || !playerId.trim()) {
    throw new Error("Choose a player profile.");
  }

  return request(
    `/coach/players/${encodeURIComponent(playerId)}/jobs`
  );
}

export const SHOOTING_HANDS = Object.freeze(["right", "left"]);

export async function uploadVideoForRole(
  file, role, playerId, token, requestId = null, shootingHand = "right"
) {
  if (!["player", "coach"].includes(role)) {
    throw new Error("Invalid account role.");
  }

  if (!SHOOTING_HANDS.includes(shootingHand)) {
    throw new Error("Choose the shooting hand: right or left.");
  }

  if (role === "coach" && (
    typeof playerId !== "string" || !playerId.trim()
  )) {
    throw new Error("Choose a Coach player profile before uploading.");
  }

  const validation = validateVideoFile(file);

  if (validation) {
    throw new Error(validation);
  }

  const form = new FormData();
  form.append("file", file, file.name);
  form.append("shooting_hand", shootingHand);

  // The backend reads player_id as a form field (Form(None)); a query
  // parameter is ignored and coach uploads then fail with HTTP 400.
  if (role === "coach") {
    form.append("player_id", playerId);
  }

  const result = await request(
    "/video/analyze",
    {
      method: "POST",
      body: form,
      headers: requestId
        ? { "X-Bullseye-Request-ID": requestId }
        : {}
    },
    true,
    token
  );

  if (!validAnalysisResponse(result)) {
    throw new Error("The server did not return a valid analysis job ID.");
  }

  return result.job_id;
}

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export async function fetchAnalysisStatus(jobId) {
  if (typeof jobId !== "string" || !UUID_PATTERN.test(jobId)) {
    throw new Error("Invalid analysis job ID.");
  }

  const status = await request(
    `/video/results/${encodeURIComponent(jobId)}/status`,
    { method: "GET", cache: "no-store" }
  );

  if (!status || !["queued", "running", "completed", "failed"].includes(status.state)) {
    throw new Error("Invalid analysis status from the Bullseye server.");
  }

  return status;
}

// 9:16 export. It waits in the same single-worker queue as analyses:
// request it, poll the status, then download the file.
const EXPORT_STATES = ["not_requested", "queued", "running", "completed", "failed"];

async function exportCall(jobId, suffix, ...args) {
  if (typeof jobId !== "string" || !UUID_PATTERN.test(jobId)) {
    throw new Error("Invalid analysis job ID.");
  }

  const status = await request(
    `/video/results/${encodeURIComponent(jobId)}/vertical-video${suffix}`,
    ...args
  );

  if (!status || !EXPORT_STATES.includes(status.state)) {
    throw new Error("Invalid export status from the Bullseye server.");
  }

  return status;
}

export function requestVerticalExport(jobId, token) {
  return exportCall(jobId, "", { method: "POST" }, true, token);
}

export function fetchVerticalExportStatus(jobId) {
  return exportCall(jobId, "/status", { method: "GET", cache: "no-store" });
}

export async function fetchAnalysisProgress(requestId) {
  if (typeof requestId !== "string" ||
      !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(requestId)) {
    throw new Error("Invalid progress request ID.");
  }

  return request(
    `/video/progress/${encodeURIComponent(requestId)}`,
    { method: "GET", cache: "no-store" }
  );
}

// Human-verified shot outcomes (made-missed, 2026-12-19). The job's owner
// labels each shot; the server counts made / missed only from these labels.
export const SHOT_OUTCOMES = Object.freeze(["made", "missed", "unknown"]);

export function fetchShotStatistics(jobId) {
  if (typeof jobId !== "string" || !UUID_PATTERN.test(jobId)) {
    throw new Error("Invalid analysis job ID.");
  }

  return request(
    `/api/jobs/${encodeURIComponent(jobId)}/shot-statistics`,
    { method: "GET", cache: "no-store" }
  );
}

export function saveShotOutcome(jobId, shotNumber, outcome, token) {
  if (typeof jobId !== "string" || !UUID_PATTERN.test(jobId)) {
    throw new Error("Invalid analysis job ID.");
  }

  if (!Number.isInteger(shotNumber) || shotNumber < 1) {
    throw new Error("Invalid shot number.");
  }

  if (!SHOT_OUTCOMES.includes(outcome)) {
    throw new Error("Choose Made, Missed or Unknown.");
  }

  return request(
    `/api/jobs/${encodeURIComponent(jobId)}/shots/${shotNumber}/outcome`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ outcome })
    },
    true,
    token
  );
}
