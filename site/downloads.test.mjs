// Tests for site/downloads.html release loading (run: node --test site/downloads.test.mjs).
//
// Runs the page's own <script> in a VM with stubbed fetch/document and checks
// that the build-time releases.json (scripts/build_releases_json.py) renders
// exactly the same stable/dev picks and download links as the full GitHub API
// response, and that the API fallback and error paths still work.
// DOWNLOADS_TEST_LIVE=1 also compares against the live API.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..");
const html = readFileSync(join(here, "downloads.html"), "utf8");
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(scriptMatch, "downloads.html has an inline <script>");
const pageScript = scriptMatch[1].replace(/\nloadReleases\(\);\s*$/, "\n");
assert.notEqual(pageScript, scriptMatch[1], "script ends with loadReleases()");

const API_URL = "https://api.github.com/repos/gptme/gptme/releases?per_page=30";
const JSON_URL = "releases.json";

// Minimal DOM: the page only uses getElementById(...).innerHTML and esc().
function makeDocument() {
  const container = { innerHTML: '<div class="loading">Loading releases...</div>' };
  return {
    container,
    getElementById: (id) => (id === "releases" ? container : null),
    createElement: () => {
      let text = "";
      return {
        set textContent(v) { text = String(v); },
        get innerHTML() {
          return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/\u00a0/g, "&nbsp;");
        },
      };
    },
  };
}

// routes: url -> { status, body } (body: string). Unlisted URLs are network errors.
async function render(routes) {
  const document = makeDocument();
  const calls = [];
  const fetch = async (url) => {
    calls.push(url);
    const r = routes[url];
    if (!r) throw new TypeError(`Failed to fetch ${url}`);
    return { ok: r.status >= 200 && r.status < 300, status: r.status, json: async () => JSON.parse(r.body) };
  };
  const ctx = vm.createContext({ document, fetch, console });
  vm.runInContext(pageScript, ctx);
  await ctx.loadReleases();
  return { html: document.container.innerHTML, calls };
}

// The trim script is Python; npm run build runs this suite, so a Node-only
// machine must skip the cross-check instead of failing the site build.
function findPython() {
  for (const bin of ["python3", "python"]) {
    try {
      execFileSync(bin, ["--version"], { stdio: "pipe" });
      return bin;
    } catch {}
  }
  return null;
}
const python = findPython();

function trimWithScript(apiBody) {
  const dir = mkdtempSync(join(tmpdir(), "releases-json-"));
  try {
    const input = join(dir, "api.json");
    const out = join(dir, "releases.json");
    writeFileSync(input, apiBody);
    execFileSync(python, [join(root, "scripts/build_releases_json.py"), out, "--input", input], { stdio: "pipe" });
    return readFileSync(out, "utf8");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

const links = (html) => [...html.matchAll(/href="([^"]+)"/g)].map((m) => m[1]);
const tags = (html) => [...html.matchAll(/<span class="release-tag">([^<]+)<\/span>/g)].map((m) => m[1]);

async function assertEquivalent(apiBody, { snapshotOnly = true } = {}) {
  const trimmed = trimWithScript(apiBody);
  const fromApi = await render({ [JSON_URL]: { status: 404, body: "" }, [API_URL]: { status: 200, body: apiBody } });
  const fromJson = await render({ [JSON_URL]: { status: 200, body: trimmed }, [API_URL]: { status: 500, body: "" } });
  assert.deepEqual(fromApi.calls, [JSON_URL, API_URL]);
  // Only a fresh snapshot skips the API; a live release still uploading its installers is stale by design.
  if (snapshotOnly) assert.deepEqual(fromJson.calls, [JSON_URL], "releases.json present: no API request");
  assert.deepEqual(tags(fromJson.html), tags(fromApi.html));
  assert.deepEqual(links(fromJson.html), links(fromApi.html));
  assert.equal(fromJson.html, fromApi.html);
  return { fromApi, trimmed };
}

test("releases.json renders the same picks and links as the API (fixture)", { skip: !python && "python3/python not on PATH" }, async () => {
  const apiBody = readFileSync(join(here, "downloads.fixture.json"), "utf8");
  const { fromApi, trimmed } = await assertEquivalent(apiBody);
  // Fixture order: draft v0.40.0, prerelease without desktop assets, then the real picks.
  assert.deepEqual(tags(fromApi.html), ["v0.39.0", "v0.39.1.dev20261215"]);
  assert.ok(links(fromApi.html).some((u) => u.endsWith(".dmg")));
  assert.ok(!trimmed.includes('"body"') && !trimmed.includes("v0.40.0"), "body and drafts dropped");
  assert.ok(trimmed.length < apiBody.length / 2);
});

test("releases.json renders the same picks and links as the API (live)", { skip: !process.env.DOWNLOADS_TEST_LIVE || (!python && "python3/python not on PATH") }, async () => {
  const res = await fetch(API_URL, { headers: process.env.GITHUB_TOKEN ? { Authorization: `Bearer ${process.env.GITHUB_TOKEN}` } : {} });
  assert.equal(res.status, 200);
  const { fromApi } = await assertEquivalent(await res.text(), { snapshotOnly: false });
  assert.equal(tags(fromApi.html).length, 2);
});

test("missing releases.json and rate-limited API shows the error", async () => {
  const body = JSON.stringify({ message: "API rate limit exceeded for 203.0.113.7." });
  const { html, calls } = await render({ [JSON_URL]: { status: 404, body: "" }, [API_URL]: { status: 403, body } });
  assert.deepEqual(calls, [JSON_URL, API_URL]);
  assert.match(html, /Failed to load releases: GitHub API returned 403/);
});

test("invalid or empty releases.json falls back to the API", async () => {
  const apiBody = readFileSync(join(here, "downloads.fixture.json"), "utf8");
  for (const bad of ["<html>not json</html>", "[]", "{}"]) {
    const { html, calls } = await render({ [JSON_URL]: { status: 200, body: bad }, [API_URL]: { status: 200, body: apiBody } });
    assert.deepEqual(calls, [JSON_URL, API_URL], bad);
    assert.deepEqual(tags(html), ["v0.39.0", "v0.39.1.dev20261215"], bad);
  }
});

// Stable releases publish whl/sdist/server-bin first and desktop installers hours
// later; a snapshot built in that window must not hide the installers.
function withoutInstallers(apiBody) {
  const releases = JSON.parse(apiBody);
  const stable = releases.find((r) => !r.prerelease && !r.draft);
  stable.assets = stable.assets.filter((a) => !/\.(dmg|exe|msi|appimage|deb|rpm)$/i.test(a.name));
  return { stable, snapshot: JSON.stringify(releases) };
}

test("snapshot whose newest stable has no installers yet falls back to the live API", { skip: !python && "python3/python not on PATH" }, async () => {
  const apiBody = readFileSync(join(here, "downloads.fixture.json"), "utf8");
  const { snapshot } = withoutInstallers(apiBody);
  const stale = trimWithScript(snapshot);
  const { html, calls } = await render({ [JSON_URL]: { status: 200, body: stale }, [API_URL]: { status: 200, body: apiBody } });
  assert.deepEqual(calls, [JSON_URL, API_URL]);
  assert.ok(links(html).some((u) => u.endsWith("/v0.39.0/gptme_0.39.0_aarch64.dmg")), "stable installer links come from the live API");
});

test("stale snapshot is still rendered when the live API fails", { skip: !python && "python3/python not on PATH" }, async () => {
  const apiBody = readFileSync(join(here, "downloads.fixture.json"), "utf8");
  const stale = trimWithScript(withoutInstallers(apiBody).snapshot);
  const { html, calls } = await render({ [JSON_URL]: { status: 200, body: stale }, [API_URL]: { status: 403, body: "{}" } });
  assert.deepEqual(calls, [JSON_URL, API_URL]);
  assert.deepEqual(tags(html), ["v0.39.0", "v0.39.1.dev20261215"]);
  assert.ok(!/Failed to load/.test(html));
});

test("snapshot with only some platforms' installers is still stale", { skip: !python && "python3/python not on PATH" }, async () => {
  const apiBody = readFileSync(join(here, "downloads.fixture.json"), "utf8");
  const releases = JSON.parse(apiBody);
  const stable = releases.find((r) => !r.prerelease && !r.draft);
  stable.assets = stable.assets.filter((a) => !/\.(dmg|exe|msi)$/i.test(a.name));
  stable.assets.push({ name: "gptme_0.39.0_amd64.deb", browser_download_url: "https://example.invalid/gptme_0.39.0_amd64.deb", size: 1, created_at: stable.published_at });
  const partial = trimWithScript(JSON.stringify(releases));
  const { html, calls } = await render({ [JSON_URL]: { status: 200, body: partial }, [API_URL]: { status: 200, body: apiBody } });
  assert.deepEqual(calls, [JSON_URL, API_URL]);
  assert.ok(links(html).some((u) => u.endsWith("/v0.39.0/gptme_0.39.0_aarch64.dmg")));
});
