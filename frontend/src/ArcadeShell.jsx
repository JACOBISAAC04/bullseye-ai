import React, { useEffect, useState } from "react";
import CourtArt from "./CourtArt.jsx";

const SOURCE_CODE_URL = "https://github.com/JACOBISAAC04/bullseye-ai";

function SourceCodeLink() {
  return (
    <a
      href={SOURCE_CODE_URL}
      target="_blank"
      rel="noopener noreferrer"
    >
      Source code
    </a>
  );
}
import {
  initialArcadeState,
  selectArcadeRole,
  selectAuthMode,
  authenticatedArcadeState,
  logoutArcadeState
} from "./arcade_navigation.js";
import {
  currentAccount,
  loginAccount,
  registerAccount,
  logoutAccount
} from "./secure_api.js";

const ROLE_NAMES = { player: "Player", coach: "Coach" };

function Brand() {
  return (
    <span className="brand">
      <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none" strokeWidth="2">
        <circle cx="12" cy="12" r="10" stroke="#FF6B1A" />
        <circle cx="12" cy="12" r="5" stroke="#3DD6F5" />
        <circle cx="12" cy="12" r="1.5" fill="#EEF2FF" />
      </svg>
      Bullseye
    </span>
  );
}

export default function ArcadeShell({ renderDashboard }) {
  const [navigation, setNavigation] = useState(initialArcadeState);
  const [account, setAccount] = useState(null);
  const [checkingSession, setCheckingSession] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  useEffect(() => {
    let active = true;

    currentAccount()
      .then(user => {
        if (!active) return;
        setNavigation(authenticatedArcadeState(user));
        setAccount(user);
      })
      .catch(() => {
        if (!active) return;
        setAccount(null);
        setNavigation(initialArcadeState());
      })
      .finally(() => {
        if (active) setCheckingSession(false);
      });

    return () => { active = false; };
  }, []);

  function chooseRole(role) {
    setError("");
    setPassword("");
    setNavigation(selectArcadeRole(role));
  }

  function changeMode(mode) {
    setError("");
    setNavigation(current => selectAuthMode(current, mode));
  }

  async function submitAuth(event) {
    event.preventDefault();
    if (busy) return;

    setBusy(true);
    setError("");

    try {
      if (navigation.authMode === "register") {
        await registerAccount(email.trim(), password, navigation.role);
      } else {
        await loginAccount(email.trim(), password);
      }

      const user = await currentAccount();
      const next = authenticatedArcadeState(user);

      if (
        navigation.authMode === "register" &&
        user.role !== navigation.role
      ) {
        throw new Error("Account role did not match registration.");
      }

      setAccount(user);
      setNavigation(next);
      setPassword("");
    } catch (err) {
      setError(err?.message || "Authentication failed.");
    } finally {
      setBusy(false);
    }
  }

  async function signOut() {
    if (busy) return;
    setBusy(true);
    setError("");

    try {
      await logoutAccount();
      setAccount(null);
      setNavigation(logoutArcadeState());
      setPassword("");
      setEmail("");
    } catch (err) {
      setError(err?.message || "Could not sign out.");
    } finally {
      setBusy(false);
    }
  }

  if (checkingSession) {
    return (
      <div className="shell">
        <div className="wrap">
          <header className="topbar"><Brand /></header>
          <p role="status">Checking your session…</p>
        </div>
      </div>
    );
  }

  if (navigation.screen === "dashboard" && account) {
    return (
      <div className="shell">
        <div className="wrap">
          <header className="topbar">
            <Brand />
            <div className="topbar-end">
              <small>{ROLE_NAMES[account.role] || account.role} account</small>
              <button className="link" onClick={signOut} disabled={busy} type="button">
                Sign out
              </button>
            </div>
          </header>
          {error && <p role="alert" className="error">{error}</p>}
          {typeof renderDashboard === "function"
            ? renderDashboard(account)
            : <p role="status">Dashboard integration pending.</p>}
          <p className="footer"><SourceCodeLink /></p>
        </div>
      </div>
    );
  }

  const registering = navigation.authMode === "register";

  return (
    <div className="shell">
      <div className="wrap">
        <header className="topbar"><Brand /></header>

        <main className="welcome">
          {navigation.screen === "welcome" ? (
            <div>
              <h1>See what your shot <em>really</em> does</h1>
              <p className="welcome-lead">
                Bullseye reads one basketball video and shows the measured
                angles, timing and ball path of every shot it can see.
              </p>
              <h2>Continue as</h2>
              <div className="roles">
                <button type="button" className="role role--main" onClick={() => chooseRole("player")}>
                  <strong>Player <i aria-hidden="true">→</i></strong>
                  <span>
                    Analyze your shots, review the measured evidence and get
                    tips based on your own average.
                  </span>
                </button>
                <button type="button" className="role" onClick={() => chooseRole("coach")}>
                  <strong>Coach</strong>
                  <span>
                    Keep named player profiles and review the evidence for
                    each player.
                  </span>
                </button>
              </div>
            </div>
          ) : (
            <div>
              <h1>{registering ? "Create your account" : "Welcome back"}</h1>
              <p className="welcome-lead">
                {ROLE_NAMES[navigation.role] || navigation.role} account
              </p>

              <form className="auth-form" onSubmit={submitAuth}>
                <label>
                  Email
                  <input
                    type="email"
                    autoComplete="email"
                    value={email}
                    onChange={event => setEmail(event.target.value)}
                    required
                    maxLength={254}
                  />
                </label>

                <label>
                  Password
                  <input
                    type="password"
                    autoComplete={registering ? "new-password" : "current-password"}
                    value={password}
                    onChange={event => setPassword(event.target.value)}
                    required
                    minLength={registering ? 12 : undefined}
                  />
                  {registering && <small>At least 12 characters</small>}
                </label>

                {error && <p role="alert" className="error">{error}</p>}

                <button type="submit" className="primary" disabled={busy}>
                  {busy ? "Please wait…" : registering ? "Create account" : "Log in"}
                </button>
              </form>

              <div className="auth-links">
                <button
                  className="link"
                  type="button"
                  onClick={() => changeMode(registering ? "login" : "register")}
                  disabled={busy}
                >
                  {registering ? "Have an account? Log in" : "New here? Sign up"}
                </button>
                <button
                  className="link"
                  type="button"
                  onClick={() => {
                    setError("");
                    setNavigation(initialArcadeState());
                  }}
                  disabled={busy}
                >
                  Change account type
                </button>
              </div>
            </div>
          )}
          <CourtArt />
        </main>

        <p className="footer">
          Results need visible evidence. What the video does not show stays unknown.{" "}
          <SourceCodeLink />
        </p>
      </div>
    </div>
  );
}
