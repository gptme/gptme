/**
 * A terminal scrollback of example requests, growing from quick fixes to
 * standing goals. Prerendered in full, so it reads and scrolls without JS;
 * `src/lib/scrollback.ts` then types new entries at the bottom, like a live
 * terminal. The list sits in a `flex-col-reverse` box, which starts at the
 * bottom and stays there as lines are added.
 */

type Entry = { note?: string; pipe?: string; ask: string; args?: string; out: string };

const entries: Entry[] = [
  { note: "quick fixes", pipe: "make test", ask: "fix the failing tests", out: "3 failures, one cause. Fixed, all green." },
  { pipe: "git diff", ask: "review this before I push", out: "One real problem: the retry loop never gives up." },
  { ask: "why is this slow?", args: "profile.txt", out: "80% of the time goes to parsing the same file twice." },
  { note: "whole projects", ask: "port this app from Flask to FastAPI, and keep the tests green", out: "41 routes moved, one commit each." },
  { ask: "read these papers and tell me what they disagree on", args: "papers/", out: "Two real disagreements. Notes in papers/README.md." },
  { ask: "make a film of this repo's history, cut to music", out: "Rendered history.mp4, 64 seconds." },
  { ask: "/dev/sdb is dying, save what you can", out: "Copying the healthy parts first, then retrying the rest." },
  { note: "automate it", ask: "restore a backup every night, and message me if it fails", out: "Timer installed. First test restore passed." },
  { ask: "when CI breaks on master, find the commit and open a fix", out: "Watching master." },
  { ask: "every Monday, tell me what I said I'd do and didn't", out: "Scheduled. This week: two things." },
  { note: "let it improve itself", ask: "read your last 50 sessions and write lessons for what keeps going wrong", out: "4 lessons written. They load when they're relevant." },
  { ask: "find your slowest tool, make it faster, and open a PR on gptme", out: "Tests pass. PR opened for review." },
  { note: "give it a goal", ask: "own this test suite: always green, always under five minutes", out: "Added to my goals. Starting with the slowest ten." },
  { ask: "learn how I work, and take on a little more every week", out: "Journal started." },
];

function Item({ note, pipe, ask, args, out }: Entry) {
  return (
    <li className="flex flex-col gap-0.5" data-entry>
      {note && (
        <span className="mt-3 text-term-muted" data-note>
          # {note}
        </span>
      )}
      <span className="block pl-[2ch] -indent-[2ch] [overflow-wrap:anywhere]">
        <span className="select-none text-term-prompt">$ </span>
        <span data-type>
          {pipe && (
            <>
              <span className="text-term-pass">{pipe}</span>
              <span className="text-term-muted"> | </span>
            </>
          )}
          <span className="text-term-pass">gptme</span> <span className="text-term-tool">"{ask}"</span>
          {args && ` ${args}`}
        </span>
      </span>
      <span className="block pl-[2ch] text-term-muted" data-out>
        {out}
      </span>
    </li>
  );
}

export function Scrollback() {
  return (
    <div
      data-scrollback
      className="overflow-hidden rounded-lg border border-term-border bg-term-bg font-mono text-term-text shadow-term max-sm:rounded-[10px]"
    >
      <div className="flex min-h-[45px] items-center justify-between gap-4 border-b border-term-border px-[18px] text-[13px] text-term-muted max-sm:min-h-[44px] max-sm:px-[14px] max-sm:text-[11px]">
        <span>~</span>
        <button
          type="button"
          hidden
          data-scrollback-toggle
          className="-mr-2 inline-flex min-h-[36px] cursor-pointer items-center rounded-sm px-2 font-mono text-term-muted hover:text-term-text max-sm:min-h-[44px]"
        >
          Pause
        </button>
      </div>
      <div
        data-scrollback-view
        role="region"
        aria-label="Example requests"
        tabIndex={0}
        className="flex h-[336px] flex-col-reverse overflow-y-auto overscroll-y-auto px-6 py-5 text-[14.5px] leading-[1.6] [scrollbar-color:var(--term-border)_transparent] [scrollbar-width:thin] max-sm:h-[320px] max-sm:p-[14px] max-sm:text-[12px]"
      >
        <ol className="m-0 flex list-none flex-col gap-2 p-0">
          {entries.map((e) => (
            <Item key={e.ask} {...e} />
          ))}
        </ol>
      </div>
    </div>
  );
}
