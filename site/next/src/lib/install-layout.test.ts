import assert from "node:assert/strict";
import { test } from "node:test";
import { createServer } from "vite";

test("the home installer copy button keeps its width when the command wraps", async () => {
  const server = await createServer({ server: { middlewareMode: true } });
  try {
    const { render } = await server.ssrLoadModule("/src/entry-server.tsx");
    const { html } = await render("/");
    const button = html.match(/<button\b[^>]*data-copy="curl -sSf https:\/\/gptme\.ai\/install\.sh \| sh"[^>]*>/)?.[0];
    assert.ok(button, "the hero must render the installer copy button");
    // w-8 alone can shrink to 18px on a 320px viewport. Keep the 32px target
    // while the adjacent command wraps (also checked in a real browser).
    assert.match(button, /class="[^"]*\bw-8\b/);
    assert.match(button, /class="[^"]*\bshrink-0\b/);

    const downloads = await render("/downloads/");
    assert.match(downloads.html, /data-copy="uv tool install --python 3\.12 gptme"/);
    assert.doesNotMatch(downloads.html, /data-copy="uv tool install gptme"/);
  } finally {
    await server.close();
  }
});
