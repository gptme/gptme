// Client entry. Pages are prerendered to static HTML, so there is no React
// hydration: this file only loads the styles and adds small enhancements.
import "./styles/index.css";
import { detectPlatform, fetchReleases, renderReleases } from "./lib/downloads.ts";
import { readmeHashRedirect } from "./lib/readme-hash.ts";

const redirectReadmeHash = () => {
  const readmeTarget = readmeHashRedirect(
    window.location.pathname,
    window.location.hash,
    (id) => document.getElementById(id) !== null,
  );
  if (readmeTarget) window.location.replace(readmeTarget);
};
redirectReadmeHash();
window.addEventListener("hashchange", redirectReadmeHash);

// Mobile menu toggle. Without JS the nav links wrap under the brand instead.
const toggle = document.querySelector<HTMLButtonElement>("[data-nav-toggle]");
const menu = document.getElementById("nav-links");
if (toggle && menu) {
  const setOpen = (open: boolean) => {
    menu.dataset.open = String(open);
    toggle.setAttribute("aria-expanded", String(open));
  };
  toggle.addEventListener("click", () => setOpen(menu.dataset.open !== "true"));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && menu.dataset.open === "true") {
      setOpen(false);
      toggle.focus();
    }
  });
}

// Copy-to-clipboard buttons, hidden until JS and the Clipboard API are available.
const status = document.getElementById("copy-status");
let copyTimer = 0;
let lastCopied: HTMLButtonElement | undefined;
document.querySelectorAll<HTMLButtonElement>("[data-copy]").forEach((btn) => {
  if (!navigator.clipboard) return;
  btn.hidden = false;
  btn.addEventListener("click", async () => {
    window.clearTimeout(copyTimer);
    if (lastCopied && lastCopied !== btn) delete lastCopied.dataset.state;
    lastCopied = btn;
    try {
      await navigator.clipboard.writeText(btn.dataset.copy ?? "");
      btn.dataset.state = "copied";
      if (status) status.textContent = "Copied to clipboard";
    } catch {
      delete btn.dataset.state;
      if (status) status.textContent = "Copy failed";
    }
    copyTimer = window.setTimeout(() => {
      delete btn.dataset.state;
      if (status) status.textContent = "";
      lastCopied = undefined;
    }, 1800);
  });
});

// /downloads/: point the main button at the visitor's platform.
const releases = document.getElementById("releases");
if (releases) {
  const platform = detectPlatform(navigator.userAgent);
  const primary = document.querySelector<HTMLAnchorElement>("[data-download-primary]");
  const highlight = () => {
    const card = platform && releases.querySelector<HTMLElement>(`[data-stable] [data-platform="${platform}"]`);
    const file = card ? card.querySelector<HTMLAnchorElement>("[data-recommended]") : null;
    if (!card || !file || !primary) return;
    card.dataset.current = "true";
    primary.href = file.href;
    // Browsers report every Mac as Intel, so say which Macs this build is for.
    primary.textContent = platform === "macOS" ? "Download for macOS (Apple silicon)" : `Download for ${platform}`;
    primary.hidden = false;
  };
  highlight();
  if (releases.dataset.refresh) {
    fetchReleases()
      .then((live) => {
        const html = renderReleases(live);
        if (!html) return;
        releases.innerHTML = html;
        highlight();
      })
      // The prerendered links (or the link to GitHub) stay in place.
      .catch(() => {});
  }
}

// Keep the poster a normal MP4 link until the native dialog is ready.
// Attaching the source on activation avoids even a metadata request on page load.
const filmLink = document.querySelector<HTMLAnchorElement>("[data-film]");
const player = document.querySelector<HTMLDialogElement>("#history-player");
const video = player?.querySelector("video");
if (filmLink && player && video && typeof player.showModal === "function") {
  // Repeat the burned-in text at a readable size in a narrow portrait player.
  const cues = video.querySelector("track");
  const milestone = player.querySelector("[data-milestone]");
  if (cues && milestone) {
    cues.addEventListener("cuechange", () => {
      const current = cues.track.activeCues?.[0];
      milestone.textContent = current instanceof VTTCue ? current.text : "";
    });
  }
  filmLink.setAttribute("aria-haspopup", "dialog");
  filmLink.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    player.showModal();
    video.src = filmLink.href;
    if (cues) cues.track.mode = "hidden";
    // If playback is blocked, the native controls are still available.
    void video.play().catch(() => {});
  });
  player.addEventListener("close", () => {
    if (player.open) return;
    if (milestone) milestone.textContent = "";
    video.pause();
    video.removeAttribute("src");
    video.load();
    filmLink.focus({ preventScroll: true });
  });
}
