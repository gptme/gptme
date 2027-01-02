import type { ReactNode } from "react";
import { CheckIcon, CopyIcon } from "../components/icons";
import { cn, eyebrow, wrap } from "../lib/cn";
import { isComplete, RELEASES_FALLBACK, RELEASES_URL, renderReleases, type Release } from "../lib/downloads";
import { links } from "../lib/links";

const lede = "m-0 max-w-[760px] text-base leading-[1.6] text-ink-2 max-sm:text-[15px]";

const more = [
  {
    tag: "gptme-agent-template",
    title: "An agent of your own",
    desc: "Give it a name, memory, tasks and a schedule. It lives in a git repository you own.",
    href: links.agentTemplate,
  },
  {
    tag: "chat.gptme.org",
    title: "Web UI",
    desc: "Nothing to install in the browser. Point it at your own gptme-server.",
    href: links.webui,
  },
  {
    tag: "gptme-contrib",
    title: "Plugins, skills and lessons",
    desc: "Community packages that add tools and teach gptme new workflows.",
    href: links.contrib,
  },
];

function Section({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section aria-labelledby={id} className="flex flex-col gap-5 border-t border-border py-12 max-sm:gap-4 max-sm:py-9">
      <h2
        id={id}
        className="m-0 text-[26px] font-semibold leading-[1.25] tracking-heading text-heading max-sm:text-[21px]"
      >
        {title}
      </h2>
      {children}
    </section>
  );
}

function Command({ children }: { children: string }) {
  return (
    <div className="flex min-h-[53px] items-center justify-between gap-[22px] rounded-md bg-term-bg py-[10px] pl-[18px] pr-[10px] font-mono text-[17px] text-term-text max-sm:min-h-12 max-sm:w-full max-sm:py-2 max-sm:pl-4 max-sm:pr-2 max-sm:text-[15px]">
      <code className="flex min-w-0 flex-1 gap-3 whitespace-nowrap [font:inherit] max-sm:whitespace-normal max-sm:break-all">
        <span className="select-none text-term-prompt" aria-hidden="true">
          $
        </span>
        <span>{children}</span>
      </code>
      <button
        type="button"
        data-copy={children}
        aria-label={`Copy: ${children}`}
        hidden
        className="group inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-sm text-term-muted hover:bg-term-header hover:text-term-text"
      >
        <CopyIcon className="group-data-[state=copied]:hidden" />
        <CheckIcon className="hidden text-term-pass group-data-[state=copied]:block" />
      </button>
    </div>
  );
}

export function Downloads({ releases }: { releases: Release[] }) {
  const html = renderReleases(releases);
  return (
    <div className={cn(wrap, "pb-16 max-sm:pb-10")}>
      <header className="flex flex-col gap-3 pb-10 pt-16 max-sm:pb-8 max-sm:pt-10">
        <p className={eyebrow}>Open source · MIT · Any model</p>
        <h1 className="m-0 text-[44px] font-semibold leading-[1.1] tracking-display text-heading max-sm:text-[34px]">
          Download gptme
        </h1>
        <p className={lede}>
          Run it on your own machine, in the terminal or as a desktop app, and connect to it from your phone.
        </p>
        <a
          data-download-primary
          hidden
          href="#app"
          className="mt-3 inline-flex items-center justify-center self-start whitespace-nowrap rounded-md bg-accent px-[22px] py-[15px] text-base font-semibold text-on-accent hover:text-on-accent hover:brightness-110 max-sm:w-full [&[hidden]]:hidden"
        >
          Download the app
        </a>
      </header>

      <Section id="cli" title="Terminal">
        <p className={lede}>
          The one-line installer works on macOS, Linux and WSL: it checks your Python, installs uv if you have neither
          uv nor pipx, and adds browser support. Or choose the tool yourself, then run{" "}
          <code className="font-mono text-[15px]">gptme</code>. gptme needs Python 3.11.5 or newer. On an older system
          Python, such as Ubuntu 22.04's, pipx and a plain uv install quietly pick an outdated release that crashes;
          with uv, add <code className="font-mono text-[15px]">--python 3.12</code>. <a href={links.gettingStarted}>Getting started</a> covers Python versions, extras
          and API keys.
        </p>
        <div className="flex flex-wrap gap-3">
          <Command>curl -sSf https://gptme.ai/install.sh | sh</Command>
          <Command>uv tool install --python 3.12 gptme</Command>
          <Command>pipx install gptme</Command>
        </div>
        <span className="sr-only" id="copy-status" role="status" aria-live="polite" />
      </Section>

      <Section id="app" title="Desktop and Android app">
        <p className={lede}>
          The desktop app comes with everything it needs, so you don't have to install Python.{" "}
          <a href={links.app}>About the app</a>
        </p>
        <div
          id="releases"
          // Set when the built page is missing files the browser may be able to find.
          data-refresh={isComplete(releases) ? undefined : "true"}
          className="flex flex-col gap-4"
          dangerouslySetInnerHTML={{ __html: html || RELEASES_FALLBACK }}
        />
        <p className="m-0 text-sm text-muted-text">
          Older versions and signatures are on <a href={RELEASES_URL}>GitHub Releases</a>. The Python package is on{" "}
          <a href="https://pypi.org/project/gptme/">PyPI</a>.
        </p>
      </Section>

      <Section id="more" title="Then go further">
        <ul className="m-0 grid list-none grid-cols-3 gap-4 p-0 max-md:grid-cols-1 max-sm:gap-[10px]">
          {more.map((m) => (
            <li key={m.title}>
              <a
                href={m.href}
                className="flex h-full flex-col gap-[10px] rounded-lg border border-border bg-surface p-[26px] text-ink-2 transition-colors hover:border-accent hover:text-ink-2 max-sm:gap-1.5 max-sm:p-[18px]"
              >
                <span className="font-mono text-[13px] text-accent max-sm:text-xs">{m.tag}</span>
                <h3 className="m-0 text-xl font-semibold leading-[1.3] text-heading max-sm:text-lg">{m.title}</h3>
                <p className="m-0 text-base leading-[1.55] text-ink-2 max-sm:text-[15px]">{m.desc}</p>
              </a>
            </li>
          ))}
        </ul>
      </Section>
    </div>
  );
}
