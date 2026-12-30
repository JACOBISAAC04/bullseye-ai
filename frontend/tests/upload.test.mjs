
import test from "node:test";
import assert from "node:assert/strict";

import {
  VIDEO_EXTENSIONS,
  validateVideoFile,
  validAnalysisResponse
} from "../src/upload.js";

test("supports backend video extensions", () => {
  for (const extension of VIDEO_EXTENSIONS) {
    assert.equal(
      validateVideoFile({
        name: `shot${extension}`,
        size: 100
      }),
      ""
    );
  }
});

test("rejects unsupported formats", () => {
  assert.match(
    validateVideoFile({
      name: "shot.pdf",
      size: 100
    }),
    /MP4/
  );
});

test("rejects empty files", () => {
  assert.match(
    validateVideoFile({
      name: "shot.mp4",
      size: 0
    }),
    /empty/
  );
});

test("accepts valid analysis job IDs", () => {
  assert.equal(
    validAnalysisResponse({
      job_id: "cb69dcf1-5285-45c1-adb2-3c81e5daf925"
    }),
    true
  );
});

test("rejects invalid analysis responses", () => {
  assert.equal(
    validAnalysisResponse({ job_id: "bad-id" }),
    false
  );

  assert.equal(
    validAnalysisResponse({}),
    false
  );
});
