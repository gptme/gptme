import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { type TestContext } from "node:test";
import {
  RELEASES_API,
  classifyAsset,
  detectPlatform,
  highlightPlatform,
  isComplete,
  macFallback,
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

// A release goes out without waiting for the Mac app, which is built and
// notarized last. Mac visitors keep getting the previous version's disk image.
function withoutMac(): Release[] {
  const releases = fixture();
  const { stable } = pickReleases(releases);
  // v0.39.0 becomes the newest stable without a .dmg; the older one has it.
  stable!.tag_name = "v0.41.2";
  stable!.published_at = "2026-12-31T00:00:00Z";
  stable!.assets = stable!.assets.filter((a) => !/\.dmg$/i.test(a.name));
  const previous: Release = {
    tag_name: "v0.41.1",
    prerelease: false,
    draft: false,
    published_at: "2026-12-20T00:00:00Z",
    assets: [{ name: "gptme_0.41.1_aarch64.dmg", size: 5e7, browser_download_url: "https://example.invalid/v0.41.1/gptme_0.41.1_aarch64.dmg" }],
  };
  return [...releases, previous];
}

const macCard = (html: string) => /data-platform="macOS".*?<ul[^>]*>(.*?)<\/ul>/.exec(html)![0];

test("a stable release without a Mac app offers the previous version's, labelled with it", () => {
  const html = renderReleases(withoutMac());
  assert.deepEqual(tags(html).slice(0, 1), ["v0.41.2"]);
  const mac = macCard(html);
  const [app, server, ...others] = links(mac);
  assert.equal(app, "https://example.invalid/v0.41.1/gptme_0.41.1_aarch64.dmg");
  assert.match(server!, /\/gptme-server-bin-[^/]*-macos-[^/]*$/); // the new release's own
  assert.deepEqual(others, []);
  assert.match(mac, /data-recommended[^>]*>Disk image \(\.dmg\), 0\.41\.1</);
  assert.match(mac, /v0\.41\.2 Mac app is not available yet, so this is v0\.41\.1/);
});

test("the previous version's Mac file goes away once the release has its own", () => {
  const releases = withoutMac();
  const { stable } = pickReleases(releases);
  stable!.assets.push({ name: "gptme_0.41.2_aarch64.dmg", size: 6e7, browser_download_url: "https://example.invalid/v0.41.2/gptme_0.41.2_aarch64.dmg" });
  assert.equal(macFallback(releases), undefined);
  const mac = macCard(renderReleases(releases));
  assert.ok(links(mac).includes("https://example.invalid/v0.41.2/gptme_0.41.2_aarch64.dmg"));
  assert.ok(!mac.includes("v0.41.1"));
});

test("the previous version's Mac file is found behind weeks of daily dev builds", async (t) => {
  const releases = withoutMac();
  const previous = releases.pop()!;
  const daily = Array.from({ length: 42 }, (_, i): Release => ({
    tag_name: `v0.41.2.dev${i}`,
    prerelease: true,
    draft: false,
    published_at: "2026-12-21T00:00:00Z",
    assets: [],
  }));
  const all = [...releases, ...daily, previous];
  // GitHub returns only as many releases as the request asks for.
  t.mock.method(globalThis, "fetch", async (url: string) =>
    Response.json(all.slice(0, Number(new URL(url).searchParams.get("per_page")))),
  );
  const page = { innerHTML: "" };
  await refreshReleases(page, () => {});
  assert.match(macCard(page.innerHTML), /Disk image \(\.dmg\), 0\.41\.1</);
});

test("no Mac fallback from a prerelease, a draft, a newer release, or when there is nothing older", () => {
  assert.equal(macFallback(withoutMac())?.release.tag_name, "v0.41.1");
  for (const [field, value] of [
    ["prerelease", true],
    ["draft", true],
    ["published_at", "2027-01-01T00:00:00Z"],
    ["assets", []],
  ] as const) {
    const releases = withoutMac();
    Object.assign(releases.at(-1)!, { [field]: value });
    // The other releases have no stable .dmg to fall back to (the dev builds' don't count).
    assert.equal(macFallback(releases), undefined, field);
    assert.ok(!macCard(renderReleases(releases)).includes(".dmg"), field);
  }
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
