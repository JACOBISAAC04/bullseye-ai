import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const shell = readFileSync(
  new URL("../src/ArcadeShell.jsx", import.meta.url),
  "utf8"
);

test("source code link points to the public repository", () => {
  assert.equal(
    shell.includes('"https://github.com/JACOBISAAC04/bullseye-ai"'),
    true
  );
  assert.equal(shell.includes('rel="noopener noreferrer"'), true);
});

test("source code link is shown signed out and signed in", () => {
  assert.equal(shell.match(/<SourceCodeLink \/>/g).length, 2);
});
