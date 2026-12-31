import React, { useEffect, useState } from "react";
import "./mask_arcade.css";
import CourtScene from "./pixel/CourtScene.jsx";

const SOURCE_CODE_URL = "https://github.com/JACOBISAAC04/bullseye-ai";

function SourceCodeLink() {
  return (
    <a
      className="arcade-link"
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

const arcadeStyles = `
  .arcade-shell {
    --arcade-yellow: #ffe43b;
    --arcade-cyan: #39f5e5;
    --arcade-pink: #ff4da8;
    --arcade-purple: #a274ff;
    --arcade-ink: #090914;
    min-height: 100vh;
    padding: 28px 18px 64px;
    color: #fffdf4;
    background:
      radial-gradient(circle at 50% 16%, #292054 0, transparent 36%),
      linear-gradient(90deg, #15112b 1px, transparent 1px),
      linear-gradient(#15112b 1px, transparent 1px),
      var(--arcade-ink);
    background-size: auto, 42px 42px, 42px 42px, auto;
    font-family: "Courier New", monospace;
  }
  .arcade-shell * { box-sizing: border-box; }
  .arcade-shell button, .arcade-shell input { font: inherit; }
  .arcade-wrap { max-width: 960px; margin: 0 auto; }
  .arcade-topline {
    display: flex; justify-content: space-between; align-items: center;
    gap: 14px; margin-bottom: 42px; flex-wrap: wrap;
    font-size: 12px; font-weight: 800; letter-spacing: .15em;
    color: var(--arcade-cyan);
  }
  .arcade-status { color: var(--arcade-yellow); }
  .arcade-stage {
    position: relative;
    border: 3px solid var(--arcade-purple);
    box-shadow: 8px 8px 0 #25134e, inset 0 0 0 5px #0c0a1b;
    padding: clamp(22px, 5vw, 54px);
    background: #0c0a1bf0;
    overflow: hidden;
  }
  .arcade-stage::before, .arcade-stage::after {
    content: ""; position: absolute; width: 45px; height: 45px;
    pointer-events: none;
  }
  .arcade-stage::before {
    top: 9px; left: 9px;
    border-top: 5px solid var(--arcade-cyan);
    border-left: 5px solid var(--arcade-cyan);
  }
  .arcade-stage::after {
    bottom: 9px; right: 9px;
    border-bottom: 5px solid var(--arcade-pink);
    border-right: 5px solid var(--arcade-pink);
  }
  .arcade-eyebrow {
    font-size: 12px; letter-spacing: .24em;
    color: var(--arcade-cyan); font-weight: 800;
  }
  .arcade-title {
    font-family: "Courier New", monospace;
    font-size: clamp(46px, 10vw, 108px);
    font-weight: 1000; line-height: .96;
    letter-spacing: -.08em;
    color: var(--arcade-yellow);
    text-shadow: 5px 5px 0 #c34a91, 10px 10px 0 #28174e;
    margin: 22px 0;
    overflow-wrap: anywhere;
  }
  .arcade-subtitle {
    font-size: clamp(14px, 2.2vw, 18px);
    color: #c9c4e7; line-height: 1.7; max-width: 600px;
  }
  .arcade-pixels {
    display: flex; gap: 10px; margin: 30px 0 35px;
    align-items: center;
  }
  .arcade-pixels span {
    display: block; width: 15px; height: 15px;
    background: var(--arcade-cyan);
    box-shadow: 5px 5px 0 #176c82;
    transform: rotate(45deg);
  }
  .arcade-pixels span:nth-child(2) { background: var(--arcade-yellow); }
  .arcade-pixels span:nth-child(3) { background: var(--arcade-pink); }
  .arcade-pixels span:nth-child(4) { background: var(--arcade-purple); }
  .arcade-section-title {
    margin: 36px 0 18px; color: #fff;
    font-size: clamp(18px, 3vw, 25px);
    letter-spacing: .08em;
  }
  .arcade-modes {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
  }
  .arcade-mode {
    text-align: left; background: #15102c;
    color: #fff; padding: 26px 22px;
    border: 3px solid var(--arcade-cyan);
    box-shadow: 6px 6px 0 #16434e;
    cursor: pointer; transition: transform .15s, box-shadow .15s;
    min-height: 188px;
  }
  .arcade-mode.coach {
    border-color: var(--arcade-pink);
    box-shadow: 6px 6px 0 #592144;
  }
  .arcade-mode:hover, .arcade-mode:focus-visible {
    transform: translate(-3px, -3px);
    box-shadow: 9px 9px 0 #45336f;
  }
  .arcade-mode-icon { font-size: 36px; display: block; margin-bottom: 15px; }
  .arcade-mode strong {
    display: block; font-size: 25px;
    color: var(--arcade-yellow); margin-bottom: 12px;
  }
  .arcade-mode small {
    display: block; font-size: 13px;
    line-height: 1.65; color: #c9c4e7;
  }
  .arcade-form { display: grid; gap: 18px; max-width: 540px; }
  .arcade-label { display: grid; gap: 9px; font-size: 13px; color: var(--arcade-cyan); }
  .arcade-input {
    width: 100%; min-width: 0; padding: 15px;
    border: 2px solid #7661ab; border-radius: 0;
    background: #080712; color: white; outline-offset: 3px;
  }
  .arcade-input:focus { border-color: var(--arcade-yellow); }
  .arcade-action {
    border: 2px solid #ffe43b; border-radius: 0;
    padding: 16px 22px; font-weight: 900;
    background: var(--arcade-yellow); color: #121024;
    cursor: pointer; box-shadow: 5px 5px 0 #bd4987;
  }
  .arcade-action:hover:not(:disabled) { filter: brightness(1.07); }
  .arcade-action:disabled { opacity: .6; cursor: wait; }
  .arcade-link {
    padding: 10px 0; border: 0; background: transparent;
    color: var(--arcade-cyan); text-decoration: underline;
    cursor: pointer; font-weight: 800;
  }
  .arcade-actions { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 22px; }
  .arcade-alert {
    border-left: 4px solid var(--arcade-pink);
    background: #30152e; color: #ffd5e7;
    padding: 13px; line-height: 1.6;
  }
  .arcade-loading { padding: 40px 0; color: var(--arcade-cyan); }
  .arcade-footer {
    color: #8d87b2; font-size: 12px;
    line-height: 1.8; margin-top: 26px;
  }
  @media (max-width: 640px) {
    .arcade-modes { grid-template-columns: 1fr; }
    .arcade-stage { padding: 30px 18px; }
    .arcade-mode { min-height: 0; }
  }
  @media (prefers-reduced-motion: reduce) {
    .arcade-shell *, .arcade-shell *::before, .arcade-shell *::after {
      transition: none !important;
      animation: none !important;
    }
  }
`;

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
      <div className="arcade-shell">
        <style>{arcadeStyles}</style>
        <div className="arcade-wrap arcade-loading" role="status">
          BULLSEYE // CHECKING SESSION...
        </div>
      </div>
    );
  }

  if (navigation.screen === "dashboard" && account) {
    return (
      <div className="arcade-shell">
        <style>{arcadeStyles}</style>
        <div className="arcade-wrap">
          <header className="arcade-topline">
            <span>BULLSEYE // {account.role.toUpperCase()} MODE</span>
            <button
              className="arcade-link"
              onClick={signOut}
              disabled={busy}
              type="button"
            >
              SIGN OUT
            </button>
          </header>
          {error && <p role="alert" className="arcade-alert">{error}</p>}
          {typeof renderDashboard === "function"
            ? renderDashboard(account)
            : <p role="status">Dashboard integration pending.</p>}
          <p className="arcade-footer"><SourceCodeLink /></p>
        </div>
      </div>
    );
  }

  return (
    <div className="arcade-shell">
      <style>{arcadeStyles}</style>
      <div className="arcade-wrap">
        <header className="arcade-topline">
          <span>BULLSEYE // ARCADE ANALYTICS</span>
          <span className="arcade-status">● LOCAL SESSION</span>
        </header>

        <main className="arcade-stage">
          <span className="arcade-eyebrow">
            {navigation.screen === "welcome"
              ? "01 // CHOOSE YOUR MODE"
              : `02 // ${navigation.role.toUpperCase()} ACCESS`}
          </span>

          <h1 className="arcade-title">BULLSEYE</h1>
          <p className="arcade-subtitle">
            YOUR SHOT. YOUR EVIDENCE. ONE VIDEO AT A TIME.

          </p>

          <CourtScene />

          {navigation.screen === "welcome" ? (
            <>
              <h2 className="arcade-section-title">CHOOSE YOUR PATH</h2>
              <div className="arcade-modes">
                <button
                  type="button"
                  className="arcade-mode"
                  onClick={() => chooseRole("player")}
                >
                  <span className="arcade-mode-icon" aria-hidden="true">●</span>
                  <strong>PLAYER</strong>
                  <small>
                    Analyze your shots, review measured evidence
                    and access personalized coaching.
                  </small>
                </button>

                <button
                  type="button"
                  className="arcade-mode coach"
                  onClick={() => chooseRole("coach")}
                >
                  <span className="arcade-mode-icon" aria-hidden="true">▣</span>
                  <strong>COACH</strong>
                  <small>
                    Manage named player profiles and review their
                    shooting evidence without personalized advice.
                  </small>
                </button>
              </div>
            </>
          ) : (
            <>
              <h2 className="arcade-section-title">
                {navigation.authMode === "login" ? "CONTINUE GAME" : "NEW PLAYER FILE"}
                {" // "}
                {navigation.role.toUpperCase()}
              </h2>

              <form className="arcade-form" onSubmit={submitAuth}>
                <label className="arcade-label">
                  EMAIL
                  <input
                    className="arcade-input"
                    type="email"
                    autoComplete="email"
                    value={email}
                    onChange={event => setEmail(event.target.value)}
                    required
                    maxLength={254}
                  />
                </label>

                <label className="arcade-label">
                  PASSWORD
                  <input
                    className="arcade-input"
                    type="password"
                    autoComplete={
                      navigation.authMode === "register"
                        ? "new-password"
                        : "current-password"
                    }
                    value={password}
                    onChange={event => setPassword(event.target.value)}
                    required
                    minLength={navigation.authMode === "register" ? 12 : undefined}
                  />
                </label>

                {error && (
                  <p role="alert" className="arcade-alert">{error}</p>
                )}

                <button
                  type="submit"
                  className="arcade-action"
                  disabled={busy}
                >
                  {busy
                    ? "PLEASE WAIT..."
                    : navigation.authMode === "login"
                      ? "START SESSION"
                      : "CREATE ACCOUNT"}
                </button>
              </form>

              <div className="arcade-actions">
                <button
                  className="arcade-link"
                  type="button"
                  onClick={() => changeMode(
                    navigation.authMode === "login" ? "register" : "login"
                  )}
                  disabled={busy}
                >
                  {navigation.authMode === "login"
                    ? "NEW HERE? SIGN UP"
                    : "HAVE AN ACCOUNT? LOG IN"}
                </button>
                <button
                  className="arcade-link"
                  type="button"
                  onClick={() => {
                    setError("");
                    setNavigation(initialArcadeState());
                  }}
                  disabled={busy}
                >
                  BACK TO MODES
                </button>
              </div>
            </>
          )}
        </main>

        <p className="arcade-footer">
          ORIGINAL PIXEL-ARCADE INTERFACE // SHOT RESULTS REQUIRE VISIBLE
          EVIDENCE // UNKNOWN MEASUREMENTS STAY UNKNOWN
          <br />
          <SourceCodeLink />
        </p>
      </div>
    </div>
  );
}