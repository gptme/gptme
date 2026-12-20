import { links } from "../lib/links";

const film = "https://s3.bob.gptme.org/artifacts/gource/gptme-history-20261219-7321a7fe.mp4";
const timeline = "/history/gptme-history.txt";

export function HistoryFilm() {
  return (
    <div id="history" className="mt-4 flex items-center gap-8 max-md:gap-5 max-sm:flex-col max-sm:items-stretch max-sm:gap-4">
      <a
        href={film}
        data-film
        aria-label="Play the history of gptme, 3 minutes 53 seconds"
        className="group relative block w-[320px] shrink-0 overflow-hidden rounded-lg bg-term-bg max-md:w-[40%] max-sm:w-full"
      >
        <img
          src="/history/gptme-history.webp"
          width="640"
          height="360"
          alt=""
          loading="lazy"
          className="block h-auto w-full"
        />
        <span className="absolute inset-0 grid place-items-center" aria-hidden="true">
          <span className="grid size-12 place-items-center rounded-full border border-white/60 bg-black/70 text-white group-hover:bg-white group-hover:text-black group-focus-visible:bg-white group-focus-visible:text-black">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="currentColor">
              <path d="M7 4 21 12 7 20Z" />
            </svg>
          </span>
          <span className="absolute right-2 bottom-2 rounded bg-black/80 px-2 py-0.5 font-mono text-xs text-white">3:53</span>
        </span>
      </a>
      <div className="max-w-[550px]">
        <h3 className="m-0 text-[23px] leading-tight font-semibold text-heading max-sm:text-xl">How gptme grew</h3>
        <p className="mt-2 mb-3 text-base text-ink-2 max-sm:text-[15px]">
          Each dot is a file. Watch people and AI agents turn three Python files into a terminal assistant,
          web UI and desktop app across six public repositories from March 2023 to December 2026.
        </p>
        <p className="m-0 text-sm text-muted-text">
          Silent film made with Gource · <a href={timeline}>Read the milestones</a> ·{" "}
          <a href={links.github + "/graphs/contributors"}>Core contributors</a>
        </p>
      </div>
      <dialog
        id="history-player"
        closedby="any"
        aria-label="How gptme grew"
        className="m-auto w-[min(94vw,150vh,1440px)] max-w-none overflow-auto rounded-xl border border-term-border bg-term-bg p-0 text-term-text backdrop:bg-black/85"
      >
        <div className="flex items-center justify-between gap-3 px-4 py-1 text-sm">
          <a className="underline" href={film}>Open MP4 (84 MB)</a>
          <form method="dialog">
            <button type="submit" className="min-h-11 cursor-pointer px-2 hover:underline">Close ×</button>
          </form>
        </div>
        <video
          aria-label="How gptme grew, silent with on-screen milestones"
          controls
          playsInline
          preload="none"
          className="block aspect-video max-h-[calc(100dvh-7rem)] w-full bg-black"
        >
          <track kind="metadata" src="/history/gptme-history.vtt" />
        </video>
        <p data-milestone className="hidden min-h-20 px-4 py-2 text-sm max-sm:portrait:block empty:hidden" />
      </dialog>
    </div>
  );
}
