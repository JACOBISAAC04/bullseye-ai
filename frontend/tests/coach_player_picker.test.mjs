import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const source = readFileSync(
  new URL("../src/CoachPlayerPicker.jsx", import.meta.url),
  "utf8"
);

test("Coach selector loads private profiles through secure API", () => {
  assert.equal(source.includes("listCoachPlayers"), true);
  assert.equal(source.includes("createCoachPlayer"), true);
});

test("Coach selector requires explicit selected player", () => {
  assert.equal(source.includes('value={selectedPlayerId || ""}'), true);
  assert.equal(source.includes('onSelect(event.target.value || null)'), true);
});

test("Coach selector supports creating a named player", () => {
  assert.equal(source.includes("cleanName = name.trim()"), true);
  assert.equal(source.includes("createCoachPlayer(cleanName)"), true);
});

test("Coach selector does not upload videos independently", () => {
  assert.equal(source.includes("uploadVideoForRole"), false);
  assert.equal(source.includes("uploadShootingVideo"), false);
});

test("Coach selector renders server-provided player names", () => {
  assert.equal(source.includes("{player.name}"), true);
  assert.equal(source.includes("key={player.id}"), true);
});