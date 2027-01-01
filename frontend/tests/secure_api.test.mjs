import test from "node:test";
import assert from "node:assert/strict";

import {
  readCsrfCookie,
  requestVerticalExport,
  fetchVerticalExportStatus,
  registerAccount,
  loginAccount,
  currentAccount,
  logoutAccount,
  listCoachPlayers,
  createCoachPlayer,
  listCoachPlayerJobs,
  uploadVideoForRole,
  inputQualityMessage,
  jobLimitMessage,
  failedAnalysisMessage,
  fetchAnalysisStatus,
  fetchShotStatistics,
  saveShotOutcome
} from "../src/secure_api.js";

function mockResponse(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return data;
    },
    clone() {
      return this;
    }
  };
}

function withFetch(handler) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  return () => {
    globalThis.fetch = original;
  };
}

test("CSRF cookie parser selects only the Bullseye CSRF cookie", () => {
  assert.equal(
    readCsrfCookie(
      "other=123; bullseye_csrf=abc%2F123; bullseye_session=private"
    ),
    "abc/123"
  );

  assert.equal(readCsrfCookie("other=123"), "");
});

test("registration uses same-origin credentials and selected role", async () => {
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({ id: "user-1", role: "player" }, 201);
  });

  try {
    const user = await registerAccount(
      "player@example.com",
      "secure-password-123",
      "player"
    );

    assert.equal(user.role, "player");
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, "/auth/register");
    assert.equal(calls[0].options.method, "POST");
    assert.equal(calls[0].options.credentials, "same-origin");

    const body = JSON.parse(calls[0].options.body);
    assert.equal(body.role, "player");
    assert.equal(body.email, "player@example.com");
  } finally {
    restore();
  }
});

test("login and current-account requests preserve cookie sessions", async () => {
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({ id: "coach-1", role: "coach" });
  });

  try {
    await loginAccount("coach@example.com", "secure-password-123");
    await currentAccount();

    assert.deepEqual(
      calls.map(call => call.url),
      ["/auth/login", "/auth/me"]
    );

    assert.ok(
      calls.every(call => call.options.credentials === "same-origin")
    );
  } finally {
    restore();
  }
});

test("logout sends CSRF token with cookie credentials", async () => {
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({ ok: true });
  });

  try {
    await logoutAccount("csrf-test-token");

    assert.equal(calls[0].url, "/auth/logout");
    assert.equal(calls[0].options.method, "POST");
    assert.equal(
      calls[0].options.headers["x-bullseye-csrf"],
      "csrf-test-token"
    );
    assert.equal(calls[0].options.credentials, "same-origin");
  } finally {
    restore();
  }
});

test("Coach profile requests use protected same-origin APIs", async () => {
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });

    if (url === "/coach/players") {
      return mockResponse([]);
    }

    return mockResponse([{ job_id: "job-1" }]);
  });

  try {
    await listCoachPlayers();
    await createCoachPlayer("Jordan", "csrf-test-token");
    await listCoachPlayerJobs("player-1");

    assert.deepEqual(
      calls.map(call => call.url),
      [
        "/coach/players",
        "/coach/players",
        "/coach/players/player-1/jobs"
      ]
    );

    assert.equal(calls[1].options.method, "POST");
    assert.equal(
      calls[1].options.headers["x-bullseye-csrf"],
      "csrf-test-token"
    );
    assert.equal(
      JSON.parse(calls[1].options.body).name,
      "Jordan"
    );
  } finally {
    restore();
  }
});

test("Coach upload requires a selected named player profile", async () => {
  let called = false;

  const restore = withFetch(async () => {
    called = true;
    return mockResponse({});
  });

  try {
    await assert.rejects(
      uploadVideoForRole(
        new Blob(["video"], { type: "video/mp4" }),
        "coach",
        "",
        "csrf-test-token", null, "right"
      ),
      /player/i
    );

    assert.equal(called, false);
  } finally {
    restore();
  }
});

test("Player upload sends CSRF and no Coach player ID", async () => {
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({
      job_id: "123e4567-e89b-12d3-a456-426614174000"
    });
  });

  try {
    await uploadVideoForRole(
      new File(["video"], "shot.mp4", { type: "video/mp4" }),
      "player",
      null,
      "csrf-test-token", null, "right"
    );

    assert.equal(calls[0].url, "/video/analyze");
    assert.equal(calls[0].options.credentials, "same-origin");
    assert.equal(
      calls[0].options.headers["x-bullseye-csrf"],
      "csrf-test-token"
    );
    assert.ok(calls[0].options.body instanceof FormData);
    assert.equal(calls[0].options.body.has("player_id"), false);
  } finally {
    restore();
  }
});

test("Coach upload includes selected player ID", async () => {
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({
      job_id: "123e4567-e89b-12d3-a456-426614174000"
    });
  });

  try {
    await uploadVideoForRole(
      new File(["video"], "shot.mp4", { type: "video/mp4" }),
      "coach",
      "player-1",
      "csrf-test-token", null, "right"
    );

    // Form field, not query string: the backend declares player_id = Form(None).
    assert.equal(calls[0].url, "/video/analyze");
    assert.equal(calls[0].options.body.get("player_id"), "player-1");
    assert.equal(calls[0].options.credentials, "same-origin");
    assert.equal(
      calls[0].options.headers["x-bullseye-csrf"],
      "csrf-test-token"
    );
  } finally {
    restore();
  }
});
test("input-quality rejection shows the server's message", async () => {
  const restore = withFetch(async () => mockResponse({
    detail: { code: "resolution_too_low", message: "The video is 320x240. Bullseye needs at least 360p." }
  }, 422));

  try {
    await assert.rejects(
      uploadVideoForRole(
        new File(["video"], "shot.mp4", { type: "video/mp4" }),
        "player", null, "csrf-test-token", null, "right"
      ),
      /needs at least 360p/
    );
  } finally {
    restore();
  }
});

test("other 422 bodies get the generic message", async () => {
  for (const body of [
    { detail: [{ loc: ["body", "file"], msg: "field required" }] },
    { detail: { code: "unknown_code", message: "<b>x</b>" } },
    { detail: { code: "resolution_too_low", message: "" } },
    { detail: { code: "rim_not_found", message: "No longer a rejection code." } },
    null
  ]) {
    assert.equal(inputQualityMessage(body), "");
    const restore = withFetch(async () => mockResponse(body, 422));
    try {
      await assert.rejects(
        uploadVideoForRole(
          new File(["video"], "shot.mp4", { type: "video/mp4" }),
          "player", null, "csrf-test-token", null, "right"
        ),
        /could not accept this video/
      );
    } finally {
      restore();
    }
  }
});


const JOB = "123e4567-e89b-12d3-a456-426614174000";
const VIDEO = () => new File(["video"], "shot.mp4", { type: "video/mp4" });

for (const [status, code, message] of [
  [409, "job_in_progress", "You already have a video being analysed."],
  [429, "daily_limit", "You can analyse up to 10 videos per day."],
  [503, "queue_full", "The server is busy right now."]
]) {
  test(`Upload refusal ${status} shows the server message`, async () => {
    const restore = withFetch(async () => mockResponse({ detail: { code, message } }, status));
    try {
      await assert.rejects(
        uploadVideoForRole(VIDEO(), "player", null, "csrf-test-token", null, "right"),
        { message }
      );
    } finally {
      restore();
    }
  });
}

test("Upload 429 without a known code keeps the generic message", async () => {
  const restore = withFetch(async () => mockResponse({ detail: "slow down" }, 429));
  try {
    await assert.rejects(
      uploadVideoForRole(VIDEO(), "player", null, "csrf-test-token", null, "right"),
      { message: "Too many requests. Please try again later." }
    );
  } finally {
    restore();
  }
});

test("Job limit and failure messages are validated", () => {
  assert.equal(jobLimitMessage({ detail: { code: "queue_full", message: "Busy." } }), "Busy.");
  assert.equal(jobLimitMessage({ detail: { code: "other", message: "x" } }), "");
  assert.equal(jobLimitMessage({ detail: { code: "queue_full", message: "x".repeat(501) } }), "");
  assert.equal(inputQualityMessage({ detail: { code: "video_too_long", message: "Too long." } }), "Too long.");
  assert.equal(failedAnalysisMessage({ error: { message: "Too small." } }), "Too small.");
  assert.equal(failedAnalysisMessage({ error: null }), "Analysis failed. Please try again later.");
  assert.equal(failedAnalysisMessage({ error: { message: "" } }), "Analysis failed. Please try again later.");
});

test("Analysis status uses the guarded job route and validates the state", async () => {
  const calls = [];
  let reply = { job_id: JOB, state: "queued", queue_position: 2, error: null };
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse(reply);
  });
  try {
    const status = await fetchAnalysisStatus(JOB);
    assert.equal(status.queue_position, 2);
    assert.equal(calls[0].url, `/video/results/${JOB}/status`);
    assert.equal(calls[0].options.cache, "no-store");

    reply = { state: "exploded" };
    await assert.rejects(fetchAnalysisStatus(JOB), /Invalid analysis status/);
    await assert.rejects(fetchAnalysisStatus("../etc"), /Invalid analysis job ID/);
    assert.equal(calls.length, 2);
  } finally {
    restore();
  }
});

test("upload sends the declared shooting hand (no default) and rejects others", async () => {
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({ job_id: "123e4567-e89b-12d3-a456-426614174000" });
  });
  const file = () => new File(["video"], "shot.mp4", { type: "video/mp4" });
  try {
    await uploadVideoForRole(file(), "player", null, "csrf-test-token", null, "right");
    assert.equal(calls[0].options.body.get("shooting_hand"), "right");
    await uploadVideoForRole(file(), "player", null, "csrf-test-token", null, "left");
    assert.equal(calls[1].options.body.get("shooting_hand"), "left");
    for (const bad of ["both", "Right", "", null, undefined]) {
      await assert.rejects(
        uploadVideoForRole(file(), "player", null, "csrf-test-token", null, bad),
        /shooting hand/
      );
    }
    assert.equal(calls.length, 2);
  } finally {
    restore();
  }
});

test("shot outcome labels use the guarded job routes with CSRF on save", async () => {
  const job = "123e4567-e89b-42d3-a456-426614174000";
  const calls = [];
  const restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({ made: 1 });
  });

  try {
    await fetchShotStatistics(job);
    await saveShotOutcome(job, 2, "made", "csrf-test-token", null, "right");

    assert.equal(calls[0].url, `/api/jobs/${job}/shot-statistics`);
    assert.equal(calls[0].options.method, "GET");
    assert.equal(calls[1].url, `/api/jobs/${job}/shots/2/outcome`);
    assert.equal(calls[1].options.method, "PUT");
    assert.equal(calls[1].options.headers["x-bullseye-csrf"], "csrf-test-token");
    assert.deepEqual(JSON.parse(calls[1].options.body), { outcome: "made" });
  } finally {
    restore();
  }
});

test("shot outcome labels reject bad input before any request", () => {
  const job = "123e4567-e89b-42d3-a456-426614174000";
  assert.throws(() => fetchShotStatistics("../x"), /Invalid analysis job ID/);
  assert.throws(() => saveShotOutcome("../x", 1, "made", "t"), /Invalid analysis job ID/);
  assert.throws(() => saveShotOutcome(job, 0, "made", "t"), /Invalid shot number/);
  assert.throws(() => saveShotOutcome(job, 1.5, "made", "t"), /Invalid shot number/);
  assert.throws(() => saveShotOutcome(job, 1, "scored", "t"), /Made, Missed or Unknown/);
});

test("9:16 export is requested with CSRF, polled, and refusals are readable", async () => {
  const job = "123e4567-e89b-42d3-a456-426614174000";
  const calls = [];
  let restore = withFetch(async (url, options) => {
    calls.push({ url, options });
    return mockResponse({ state: "queued", queue_position: 2 });
  });
  try {
    assert.equal((await requestVerticalExport(job, "csrf-test-token")).queue_position, 2);
    await fetchVerticalExportStatus(job);
    assert.equal(calls[0].url, `/video/results/${job}/vertical-video`);
    assert.equal(calls[0].options.method, "POST");
    assert.equal(calls[0].options.headers["x-bullseye-csrf"], "csrf-test-token");
    assert.equal(calls[1].url, `/video/results/${job}/vertical-video/status`);
    await assert.rejects(fetchVerticalExportStatus("../x"), /Invalid analysis job ID/);
  } finally {
    restore();
  }

  const refuse = (status, body) => withFetch(async () =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));
  restore = refuse(503, { detail: { code: "queue_full", message: "The server is busy right now." } });
  try {
    await assert.rejects(requestVerticalExport(job, "t"), /server is busy/);
  } finally {
    restore();
  }
  restore = refuse(404, { detail: "x" });
  try {
    await assert.rejects(requestVerticalExport(job, "t"), /not available for this analysis/);
  } finally {
    restore();
  }
});
