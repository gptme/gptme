import assert from "node:assert/strict";
import { test } from "node:test";
import { createServer } from "vite";

test("installer markup preserves the copy target and selects a supported Python", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async (input: string | URL | Request) => {
    const url = input instanceof Request ? input.url : String(input);
    if (url === "https://raw.githubusercontent.com/gptme/stats/master/data/summary.json") {
      return Response.json({ generated_at: "2026-12-31", stars: 0, contributors: 0 });
    }
    if (url === "https://api.github.com/repos/gptme/gptme/releases?per_page=30") {
      return Response.json([]);
    }
    assert.fail(`unexpected request in installer markup test: ${url}`);
  });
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
    assert.deepEqual(fetch.mock.calls.map((call) => call.arguments[0]), [
      "https://raw.githubusercontent.com/gptme/stats/master/data/summary.json",
      "https://api.github.com/repos/gptme/gptme/releases?per_page=30",
    ]);
  } finally {
    await server.close();
  }
});
