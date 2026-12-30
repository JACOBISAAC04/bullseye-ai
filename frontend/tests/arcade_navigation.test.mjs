import test from "node:test";
import assert from "node:assert/strict";

import {
  initialArcadeState,
  selectArcadeRole,
  selectAuthMode,
  authenticatedArcadeState,
  logoutArcadeState,
  canEnterDashboard
} from "../src/arcade_navigation.js";

test("new visitors begin at Player/Coach mode selection", () => {
  assert.deepEqual(initialArcadeState(), {
    screen: "welcome",
    role: null,
    authMode: "login"
  });
});

test("Player selection opens Player login", () => {
  assert.deepEqual(selectArcadeRole("player"), {
    screen: "auth",
    role: "player",
    authMode: "login"
  });
});

test("Coach selection opens Coach login", () => {
  assert.deepEqual(selectArcadeRole("coach"), {
    screen: "auth",
    role: "coach",
    authMode: "login"
  });
});

test("invalid roles cannot select a mode", () => {
  assert.throws(() => selectArcadeRole("admin"), /role/i);
  assert.throws(() => selectArcadeRole(null), /role/i);
});

test("sign-up mode retains the selected role", () => {
  assert.deepEqual(
    selectAuthMode(selectArcadeRole("coach"), "register"),
    {
      screen: "auth",
      role: "coach",
      authMode: "register"
    }
  );
});

test("invalid authentication modes are rejected", () => {
  assert.throws(
    () => selectAuthMode(selectArcadeRole("player"), "guest"),
    /mode/i
  );
});

test("authenticated role comes from the server, not UI selection", () => {
  assert.deepEqual(
    authenticatedArcadeState({ id: "u1", role: "player" }),
    {
      screen: "dashboard",
      role: "player",
      authMode: "login"
    }
  );
});

test("unrecognized server roles cannot enter dashboard", () => {
  assert.throws(
    () => authenticatedArcadeState({ id: "u1", role: "admin" }),
    /role/i
  );
});

test("unauthenticated visitors cannot enter dashboard", () => {
  assert.equal(canEnterDashboard(null), false);
  assert.equal(canEnterDashboard({ role: "player" }), false);
  assert.equal(
    canEnterDashboard({ id: "u1", role: "coach" }),
    true
  );
});

test("logout returns to role selection without preserving access", () => {
  assert.deepEqual(logoutArcadeState(), initialArcadeState());
});