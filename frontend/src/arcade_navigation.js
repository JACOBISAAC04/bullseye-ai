const ROLES = new Set(["player", "coach"]);
const AUTH_MODES = new Set(["login", "register"]);

export function initialArcadeState() {
  return {
    screen: "welcome",
    role: null,
    authMode: "login"
  };
}

export function selectArcadeRole(role) {
  if (!ROLES.has(role)) {
    throw new Error("Invalid Player/Coach role.");
  }

  return {
    screen: "auth",
    role,
    authMode: "login"
  };
}

export function selectAuthMode(state, mode) {
  if (!AUTH_MODES.has(mode)) {
    throw new Error("Invalid authentication mode.");
  }

  if (
    !state ||
    state.screen !== "auth" ||
    !ROLES.has(state.role)
  ) {
    throw new Error("Select a valid role before authentication.");
  }

  return {
    screen: "auth",
    role: state.role,
    authMode: mode
  };
}

export function canEnterDashboard(account) {
  return Boolean(
    account &&
    typeof account === "object" &&
    typeof account.id === "string" &&
    account.id.trim() &&
    ROLES.has(account.role)
  );
}

export function authenticatedArcadeState(account) {
  if (!canEnterDashboard(account)) {
    throw new Error("Invalid authenticated account role.");
  }

  return {
    screen: "dashboard",
    role: account.role,
    authMode: "login"
  };
}

export function logoutArcadeState() {
  return initialArcadeState();
}