import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { type TestContext } from "node:test";
import {
  RELEASES_API,
  classifyAsset,
  detectPlatform,
  highlightPlatform,
  isComplete,
  pickReleases,
  refreshReleases,
  renderReleases,
  type Release,
} from "./downloads.ts";

// A saved GitHub API response: draft v0.40.0, a prerelease without desktop
// assets, then the real picks (v0.39.0 and v0.39.1.dev20261215).
const fixture = (): Release[] =>
  JSON.parse(readFileSync(new URL("./downloads.fixture.json", import.meta.url), "utf8")) as Release[];

const links = (html: string) => [...html.matchAll(/href="([^"]+)"/g)].map((m) => m[1]);
const tags = (html: string) => [...html.matchAll(/data-release-tag[^>]*>([^<]+)</g)].map((m) => m[1]);

test("picks the latest stable and the latest dev build with desktop assets", () => {
  const html = renderReleases(fixture());
  assert.deepEqual(tags(html), ["v0.39.0", "v0.39.1.dev20261215"]);
  assert.ok(links(html).some((u) => u.endsWith("/v0.39.0/gptme_0.39.0_aarch64.dmg")));
  assert.ok(!html.includes("v0.40.0"), "drafts are never shown");
});

test("each platform lists the recommended build first and the bare server last", () => {
  const linux = /data-platform="Linux".*?<ul[^>]*>(.*?)<\/ul>/.exec(renderReleases(fixture()))![1];
  const names = links(linux).map((u) => u.split("/").pop());
  assert.match(names[0]!, /\.AppImage$/);
  assert.match(names.at(-1)!, /^gptme-server-bin/);
});

test("a dev build older than the stable release is left out", () => {
  const releases = fixture();
  const { stable } = pickReleases(releases);
  stable!.published_at = "2027-01-01T00:00:00Z";
  assert.deepEqual(tags(renderReleases(releases)), ["v0.39.0"]);
});

test("every file of a release is classified or deliberately skipped", () => {
  const kinds = Object.fromEntries(
    [
      "gptme-0.39.0-py3-none-any.whl",
      "gptme-0.39.0.tar.gz",
      "gptme_0.39.0_aarch64.app.tar.gz",
      "gptme_0.39.0_amd64.AppImage.sig",
      "gptme_0.39.0_universal.aab",
      "latest.json",
      "gptme_0.39.0_aarch64.dmg",
      "gptme_0.39.0_x64-setup.exe",
      "gptme_0.39.0_amd64.AppImage",
      "gptme_0.39.0_amd64.deb",
      "gptme-0.39.0-1.x86_64.rpm",
      "gptme_0.39.0_universal.apk",
      "gptme-server-bin-0.39.0-linux-x64.tar.gz",
      "gptme-server-bin-0.39.0-macos-arm64.tar.gz",
    ].map((n) => [n, classifyAsset(n)]),
  );
  const skipped = Object.keys(kinds).filter((n) => kinds[n] === null);
  assert.equal(skipped.length, 6);
  assert.equal(kinds["gptme_0.39.0_aarch64.dmg"]?.platform, "macOS");
  assert.equal(kinds["gptme-server-bin-0.39.0-macos-arm64.tar.gz"]?.platform, "macOS");
  assert.equal(kinds["gptme-server-bin-0.39.0-macos-arm64.tar.gz"]?.recommended, false);
  assert.equal(kinds["gptme-0.39.0-1.x86_64.rpm"]?.platform, "Linux");
  assert.equal(kinds["gptme_0.39.0_x64-setup.exe"]?.recommended, true);
  assert.equal(kinds["gptme_0.39.0_universal.apk"]?.recommended, true);
});

// Stable releases publish wheels and server binaries first and desktop
// installers hours later. A page built in that window asks GitHub again.
test("a stable release still uploading any platform's installers is incomplete", () => {
  assert.equal(isComplete(fixture()), true);
  for (const missing of [/\.dmg$/i, /\.(exe|msi)$/i, /\.(appimage|deb|rpm)$/i]) {
    const releases = fixture();
    const { stable } = pickReleases(releases);
    stable!.assets = stable!.assets.filter((a) => !missing.test(a.name));
    assert.equal(isComplete(releases), false, String(missing));
  }
  assert.equal(isComplete([]), false);
});

test("no releases renders nothing, so the page keeps its link to GitHub", () => {
  assert.equal(renderReleases([]), "");
});

test("release data is escaped", () => {
  const releases = fixture();
  const { stable } = pickReleases(releases);
  stable!.tag_name = '"><img src=x>';
  stable!.assets[0] = { name: "x.dmg", size: 1, browser_download_url: '"><script>' };
  const html = renderReleases(releases);
  assert.ok(!html.includes("<img") && !html.includes("<script"));
});

test("detects the platforms gptme has an app for", () => {
  const ua = {
    macOS: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    Windows: "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    Linux: "Mozilla/5.0 (X11; Linux x86_64)",
    Android: "Mozilla/5.0 (Linux; Android 15; Pixel 9)",
  };
  for (const [name, value] of Object.entries(ua)) assert.equal(detectPlatform(value), name);
  assert.equal(detectPlatform("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)"), null);
  assert.equal(detectPlatform("Mozilla/5.0 (X11; CrOS x86_64 14541.0.0)"), null);
});

// The browser refresh, used when the build couldn't list every installer.
async function refresh(t: TestContext, respond: () => Response | Promise<Response>) {
  const fetched = t.mock.method(globalThis, "fetch", async () => respond());
  const page = { innerHTML: "prerendered" };
  let updates = 0;
  await refreshReleases(page, () => updates++);
  assert.deepEqual(fetched.mock.calls.map((c) => (c.arguments as unknown[])[0]), [RELEASES_API]);
  return { html: page.innerHTML, updates };
}

test("a successful refresh replaces the links and updates the main button", async (t) => {
  const { html, updates } = await refresh(t, () => Response.json(fixture()));
  assert.equal(html, renderReleases(fixture()));
  assert.ok(links(html).some((u) => u.endsWith("/v0.39.0/gptme_0.39.0_aarch64.dmg")));
  assert.equal(updates, 1);
});

for (const [name, respond] of Object.entries({
  "rate-limited": () => Response.json({ message: "API rate limit exceeded" }, { status: 403 }),
  unreachable: () => Promise.reject(new TypeError("fetch failed")),
  "not JSON": () => new Response("<html>"),
  "not a list": () => Response.json({}),
  empty: () => Response.json([]),
})) {
  test(`a refresh that is ${name} keeps the prerendered links`, async (t) => {
    assert.deepEqual(await refresh(t, respond), { html: "prerendered", updates: 0 });
  });
}

test("the main button points at the visitor's platform, and stays hidden without a build for it", () => {
  const file = { href: "https://example.invalid/gptme.dmg" };
  const card = { dataset: {} as Record<string, string>, querySelector: () => file };
  const page = (found: unknown) => ({ querySelector: () => found }) as unknown as ParentNode;
  const button = () => ({ href: "", textContent: "", hidden: true }) as unknown as HTMLAnchorElement;

  const shown = button();
  highlightPlatform(page(card), shown, "macOS");
  assert.deepEqual({ ...shown }, { href: file.href, textContent: "Download for macOS (Apple silicon)", hidden: false });
  assert.equal(card.dataset.current, "true");

  for (const [found, platform] of [[null, "macOS"], [card, null]] as const) {
    const hidden = button();
    highlightPlatform(page(found), hidden, platform);
    assert.equal(hidden.hidden, true);
  }
});
