// Server entry: renders each route to static HTML at build time
// (scripts/prerender.mjs) and on request in dev (vite.config.ts).
import type { ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Head, Layout, type PageMeta } from "./components/Layout";
import { fetchReleases, type Release } from "./lib/downloads";
import { renderReadme } from "./lib/readme";
import { getStats, resolveCharts } from "./lib/stats";
import { Downloads } from "./routes/Downloads";
import { Home } from "./routes/Home";
import { Readme } from "./routes/Readme";
import { Stats, statsCharts } from "./routes/Stats";

export const routes = [
  { path: "/", file: "index.html" },
  { path: "/readme/", file: "readme/index.html" },
  { path: "/stats/", file: "stats/index.html" },
  { path: "/downloads/", file: "downloads/index.html" },
];

/** Releases for /downloads/. Like the stats, a failed fetch never fails the build: the browser then asks GitHub. */
async function getReleases(): Promise<Release[]> {
  // With a token, CI isn't limited to the 60 requests/hour its shared IP gets.
  const token = process.env.GITHUB_TOKEN || process.env.GH_TOKEN;
  try {
    return await fetchReleases(token ? { Authorization: `Bearer ${token}` } : {});
  } catch (err) {
    console.warn(`[site-next] could not fetch releases (${(err as Error).message}); /downloads/ will load them live`);
    return [];
  }
}

export async function render(path: string): Promise<{ head: string; html: string }> {
  const stats = await getStats();

  let meta: PageMeta;
  let page: ReactElement;
  if (path === "/stats/") {
    meta = {
      title: "Stats · gptme",
      description:
        "gptme usage and community stats: GitHub stars, PyPI and release downloads, contributors. Collected daily by gptme/stats.",
      path,
    };
    const [stars, pypi, releases] = await Promise.all([
      resolveCharts(statsCharts.stars),
      resolveCharts(statsCharts.pypi),
      resolveCharts(statsCharts.releases),
    ]);
    page = <Stats stats={stats} charts={{ stars, pypi, releases }} />;
  } else if (path === "/downloads/") {
    meta = {
      title: "Download gptme",
      description:
        "Download gptme for macOS, Windows, Linux and Android, or install it in your terminal with pipx or uv. Open source, MIT.",
      path,
    };
    page = <Downloads releases={await getReleases()} />;
  } else if (path === "/readme/") {
    meta = {
      title: "README · gptme",
      description: "The gptme README: features, demos, getting started and the ecosystem.",
      path,
    };
    page = <Readme html={renderReadme()} />;
  } else {
    meta = {
      title: "gptme: an AI agent that lives in your terminal",
      description:
        "gptme is an open-source AI agent that lives in your terminal. Bring Claude, GPT, Gemini, Grok, DeepSeek, or a local model.",
      path: "/",
    };
    page = <Home stats={stats} />;
  }

  return {
    head: renderToStaticMarkup(<Head {...meta} />),
    html: renderToStaticMarkup(<Layout stats={stats}>{page}</Layout>),
  };
}
