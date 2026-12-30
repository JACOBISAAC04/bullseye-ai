import React, { useEffect, useState } from "react";
import {
  listCoachPlayers,
  createCoachPlayer
} from "./secure_api.js";

export function normalizeCoachPlayers(response) {
  const rows = Array.isArray(response)
    ? response
    : Array.isArray(response?.players)
      ? response.players
      : [];

  return rows.filter(player =>
    player &&
    typeof player.id === "string" &&
    player.id.length > 0 &&
    typeof player.name === "string" &&
    player.name.trim().length > 0
  );
}

export default function CoachPlayerPicker({
  selectedPlayerId,
  onSelect
}) {
  const [players, setPlayers] = useState([]);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    listCoachPlayers()
      .then(response => {
        if (active) setPlayers(normalizeCoachPlayers(response));
      })
      .catch(err => {
        if (active) setError(err?.message || "Could not load player profiles.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => { active = false; };
  }, []);

  async function addPlayer(event) {
    event.preventDefault();
    const cleanName = name.trim();

    if (!cleanName || busy) return;

    setBusy(true);
    setError("");

    try {
      const created = await createCoachPlayer(cleanName);

      if (
        !created ||
        typeof created.id !== "string" ||
        !created.id
      ) {
        throw new Error("Server did not return a player profile ID.");
      }

      const refreshed = normalizeCoachPlayers(await listCoachPlayers());

      setPlayers(refreshed);
      setName("");

      if (refreshed.some(player => player.id === created.id)) {
        onSelect(created.id);
      } else {
        throw new Error("Created player was not found in your profile list.");
      }
    } catch (err) {
      setError(err?.message || "Could not create player profile.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="arcade-coach-picker" aria-label="Coach player profiles">
      <h2>PLAYER FILES // COACH MODE</h2>
      <p>
        Select a named player before uploading a shooting video.
        Profiles are private to your Coach account.
      </p>

      {loading ? (
        <p role="status">LOADING PLAYER FILES...</p>
      ) : (
        <label>
          ACTIVE PLAYER
          <select
            value={selectedPlayerId || ""}
            onChange={event => onSelect(event.target.value || null)}
            disabled={busy}
            required
          >
            <option value="">-- SELECT PLAYER --</option>
            {players.map(player => (
              <option key={player.id} value={player.id}>
                {player.name}
              </option>
            ))}
          </select>
        </label>
      )}

      <form onSubmit={addPlayer}>
        <label>
          NEW PLAYER NAME
          <input
            type="text"
            value={name}
            maxLength={100}
            onChange={event => setName(event.target.value)}
            placeholder="Player name"
            required
            disabled={busy}
          />
        </label>
        <button type="submit" disabled={busy || !name.trim()}>
          {busy ? "CREATING..." : "+ CREATE PLAYER FILE"}
        </button>
      </form>

      {error && <p role="alert">{error}</p>}
      {!loading && players.length === 0 && !error && (
        <p>No player files yet. Create one to begin.</p>
      )}
    </section>
  );
}