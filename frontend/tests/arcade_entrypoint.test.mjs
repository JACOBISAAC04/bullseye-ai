import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = readFileSync(
  new URL("../src/main.jsx", import.meta.url),
  "utf8"
);

test("entrypoint imports authenticated arcade shell", () => {
  assert.equal(
    /import\s+ArcadeShell\s+from\s+["']\.\/ArcadeShell\.jsx["']/.test(source),
    true
  );
});

test("entrypoint mounts arcade shell", () => {
  const root = source.slice(source.lastIndexOf("createRoot("));
  assert.equal(/<ArcadeShell\b/.test(root), true);
});

test("legacy dashboard and recovery are not mounted at root", () => {
  const root = source.slice(source.lastIndexOf("createRoot("));
  assert.equal(/<App\s*\/>/.test(root), false);
  assert.equal(/<PreviousAnalysisRecovery\b/.test(root), false);
});

test("shot evidence rendering remains available", () => {
  assert.equal(/function\s+ShotCard\s*\(/.test(source), true);
  assert.equal(source.includes("trajectory_2d"), true);
  assert.equal(source.includes("mechanicsRows(shot)"), true);
});

test("legacy unauthenticated upload call is removed", () => {
  assert.equal(/\bawait\s+uploadShootingVideo\s*\(/.test(source), false);
});