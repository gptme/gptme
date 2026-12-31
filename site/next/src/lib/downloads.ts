// Release data and markup for /downloads/.
//
// The page is prerendered with the releases known at build time, so the
// download links are plain HTML. docs.yml rebuilds the site daily and after
// every release's assets are uploaded. The same renderer runs in the browser
// (src/client.ts) for the two cases where the built page can't be trusted: the
// build couldn't reach GitHub, or the newest stable was still uploading its
// installers (see isComplete).
//
// Client code imports this file, so keep it free of dependencies.

const REPO = "gptme/gptme";
export const RELEASES_URL = `https://github.com/${REPO}/releases`;
// The dev pick (newest prerelease with desktop assets) can be several releases
// back, and the previous stable (macFallback) further: 42 between v0.31 and
// v0.32, when dev builds came daily. 100 is the most GitHub gives in one page.
export const RELEASES_API = `https://api.github.com/repos/${REPO}/releases?per_page=100`;

export interface Asset {
  name: string;
  browser_download_url: string;
  size: number;
}

export interface Release {
  tag_name: string;
  prerelease: boolean;
  draft: boolean;
  published_at: string;
  assets: Asset[];
}

export type Platform = "macOS" | "Windows" | "Linux" | "Android";

const PLATFORMS: Array<{ name: Platform; note: string }> = [
  { name: "macOS", note: "Apple silicon" },
  { name: "Windows", note: "64-bit" },
  { name: "Linux", note: "x86-64" },
  { name: "Android", note: "Connects to gptme.ai or your own gptme-server over https" },
];

interface Download {
  platform: Platform;
  label: string;
  recommended: boolean;
  /** Standalone gptme-server, listed after the app builds. */
  server?: boolean;
}

/** What an asset is, or null for files nobody should pick by hand (signatures, wheels, updater bundles). */
export function classifyAsset(name: string): Download | null {
  const server = /^gptme-server-bin-.*-(linux|macos|windows)-[^-]+\.(tar\.gz|zip)$/i.exec(name);
  if (server) {
    const os = server[1].toLowerCase();
    const platform = os === "macos" ? "macOS" : os === "windows" ? "Windows" : "Linux";
    return { platform, label: `gptme-server only (.${server[2]})`, recommended: false, server: true };
  }
  if (/\.dmg$/i.test(name)) return { platform: "macOS", label: "Disk image (.dmg)", recommended: true };
  if (/\.exe$/i.test(name)) return { platform: "Windows", label: "Installer (.exe)", recommended: true };
  if (/\.msi$/i.test(name)) return { platform: "Windows", label: "Installer (.msi)", recommended: false };
  if (/\.appimage$/i.test(name)) return { platform: "Linux", label: "AppImage", recommended: true };
  if (/\.deb$/i.test(name)) return { platform: "Linux", label: "Debian, Ubuntu (.deb)", recommended: false };
  if (/\.rpm$/i.test(name)) return { platform: "Linux", label: "Fedora, openSUSE (.rpm)", recommended: false };
  if (/\.apk$/i.test(name)) {
    const arch = /_([^_]+)\.apk$/i.exec(name)?.[1];
    if (!arch || arch === "universal") return { platform: "Android", label: "APK", recommended: true };
    return { platform: "Android", label: `APK (${arch})`, recommended: false };
  }
  return null;
}

/** Latest stable, and the latest prerelease that has desktop builds if it is newer than that stable. */
export function pickReleases(releases: Release[]): { stable?: Release; dev?: Release } {
  const published = releases.filter((r) => !r.draft);
  const stable = published.find((r) => !r.prerelease);
  const dev = published.find((r) => r.prerelease && r.assets.some((a) => /\.(dmg|appimage)$/i.test(a.name)));
  const devIsNewer = dev && (!stable || dev.published_at > stable.published_at);
  return { stable, dev: devIsNewer ? dev : undefined };
}

/**
 * The Mac disk image of the newest older stable release, for when the newest
 * stable has none yet (the Mac app is built and notarized last, and a release
 * goes out without waiting for it). Mac visitors then still get a working app,
 * labelled with its own version, until the new one is uploaded.
 */
export function macFallback(releases: Release[]): { release: Release; asset: Asset } | undefined {
  const { stable } = pickReleases(releases);
  if (!stable || stable.assets.some((a) => /\.dmg$/i.test(a.name))) return undefined;
  for (const release of releases) {
    if (release.draft || release.prerelease || release === stable) continue;
    if (release.published_at >= stable.published_at) continue;
    const asset = release.assets.find((a) => /\.dmg$/i.test(a.name));
    if (asset) return { release, asset };
  }
  return undefined;
}

// Desktop installers are uploaded hours after the release itself, one platform
// at a time. Until each platform has one, ask GitHub again from the browser.
const INSTALLERS = [/\.dmg$/i, /\.(exe|msi)$/i, /\.(appimage|deb|rpm)$/i];

export function isComplete(releases: Release[]): boolean {
  const { stable } = pickReleases(releases);
  return !!stable && INSTALLERS.every((re) => stable.assets.some((a) => re.test(a.name)));
}

export function esc(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

export function formatSize(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

function formatDay(iso: string): string {
  return new Date(iso).toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
}

const rank = (d: Download) => (d.recommended ? 0 : d.server ? 2 : 1);

function renderCards(release: Release, mac?: { release: Release; asset: Asset }): string {
  const found = release.assets.flatMap((asset) => {
    const kind = classifyAsset(asset.name);
    return kind ? [{ ...kind, asset }] : [];
  });
  if (mac) {
    const version = mac.release.tag_name.replace(/^v/, "");
    found.push({ ...classifyAsset(mac.asset.name)!, label: `Disk image (.dmg), ${version}`, asset: mac.asset });
  }
  return PLATFORMS.map(({ name, note: baseNote }) => {
    const note =
      mac && name === "macOS"
        ? `${baseNote}. The ${release.tag_name} Mac app is still being built; this is ${mac.release.tag_name}, and this page switches over when it is ready.`
        : baseNote;
    const items = found
      .filter((d) => d.platform === name)
      .sort((a, b) => rank(a) - rank(b));
    if (items.length === 0) return "";
    const rows = items
      .map(
        ({ asset, label, recommended }) =>
          `<li class="flex items-baseline justify-between gap-3"><a href="${esc(asset.browser_download_url)}"${
            recommended ? " data-recommended" : ""
          } class="${recommended ? "font-semibold text-accent" : "text-ink-2"} hover:text-accent-2-text">${esc(
            label,
          )}</a><span class="shrink-0 font-mono text-[13px] text-muted-text">${formatSize(asset.size)}</span></li>`,
      )
      .join("");
    return `<div data-platform="${name}" class="flex flex-col gap-3 rounded-lg border border-border bg-surface px-5 py-[18px] data-[current=true]:border-accent"><div class="flex flex-col gap-0.5"><h3 class="m-0 text-[17px] font-semibold text-heading">${name}</h3><p class="m-0 text-[13px] leading-[1.45] text-muted-text">${esc(
      note,
    )}</p></div><ul class="m-0 flex list-none flex-col gap-2 p-0 text-[15px]">${rows}</ul></div>`;
  }).join("");
}

const grid = "grid grid-cols-4 gap-4 max-lg:grid-cols-2 max-sm:grid-cols-1 max-sm:gap-3";

function versionLine(release: Release): string {
  const tag = esc(release.tag_name);
  return `<p class="m-0 font-mono text-[14px] text-muted-text"><a data-release-tag href="${RELEASES_URL}/tag/${tag}">${tag}</a> · ${formatDay(
    release.published_at,
  )}</p>`;
}

/** Download cards for the latest stable release, with the dev build folded below. */
export function renderReleases(releases: Release[]): string {
  const { stable, dev } = pickReleases(releases);
  let html = "";
  if (stable) {
    html += `${versionLine(stable)}<div data-stable class="${grid}">${renderCards(stable, macFallback(releases))}</div>`;
  }
  if (dev) {
    html += `<details class="rounded-lg border border-border px-5 py-4"${stable ? "" : " open"}><summary class="cursor-pointer text-[15px] font-medium text-ink">Development build</summary><div class="flex flex-col gap-4 pt-4"><p class="m-0 text-[15px] leading-[1.55] text-ink-2">Newer than the stable release and less tested.</p>${versionLine(
      dev,
    )}<div class="${grid}">${renderCards(dev)}</div></div></details>`;
  }
  return html;
}

/** Shown when no release data is available, in the build or in the browser. */
export const RELEASES_FALLBACK = `<p class="m-0 text-base text-ink-2">Get the desktop and Android builds from <a href="${RELEASES_URL}/latest">the latest release on GitHub</a>.</p>`;

export async function fetchReleases(headers: Record<string, string> = {}): Promise<Release[]> {
  const res = await fetch(RELEASES_API, { headers, signal: AbortSignal.timeout(10_000) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data: unknown = await res.json();
  if (!Array.isArray(data)) throw new Error("unexpected response");
  return data as Release[];
}

/**
 * Replace the prerendered links with live ones, then call onUpdate. If GitHub
 * can't be reached or has no releases, what is on the page stays.
 */
export async function refreshReleases(container: { innerHTML: string }, onUpdate: () => void): Promise<void> {
  let html = "";
  try {
    html = renderReleases(await fetchReleases());
  } catch {
    return;
  }
  if (!html) return;
  container.innerHTML = html;
  onUpdate();
}

/** Mark the visitor's platform card and point the main button at its recommended file. */
export function highlightPlatform(
  container: Pick<ParentNode, "querySelector">,
  primary: HTMLAnchorElement | null,
  platform: Platform | null,
): void {
  const card = platform && container.querySelector<HTMLElement>(`[data-stable] [data-platform="${platform}"]`);
  const file = card ? card.querySelector<HTMLAnchorElement>("[data-recommended]") : null;
  if (!card || !file || !primary) return;
  card.dataset.current = "true";
  primary.href = file.href;
  // Browsers report every Mac as Intel, so say which Macs this build is for.
  primary.textContent = platform === "macOS" ? "Download for macOS (Apple silicon)" : `Download for ${platform}`;
  primary.hidden = false;
}

/** Platform of the visitor's device, if gptme has an app for it. */
export function detectPlatform(userAgent: string): Platform | null {
  if (/android/i.test(userAgent)) return "Android";
  if (/iphone|ipad|ipod/i.test(userAgent)) return null;
  if (/windows/i.test(userAgent)) return "Windows";
  if (/macintosh|mac os x/i.test(userAgent)) return "macOS";
  if (/linux|x11/i.test(userAgent) && !/cros/i.test(userAgent)) return "Linux";
  return null;
}
