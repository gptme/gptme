<p align="center">
  <img src="https://gptme.org/media/logo.png" width=150 />
</p>

<h1 align="center">gptme</h1>

<p align="center">
<i>/ʤiː piː tiː miː/</i>
<br>
<sub><a href="https://gptme.org/docs/misc/acronyms.html">what does it stand for?</a></sub>
</p>

<!-- Links -->
<p align="center">
  <a href="https://gptme.org/docs/getting-started.html">Getting Started</a>
  •
  <a href="https://gptme.org/downloads/">Downloads</a>
  •
  <a href="https://gptme.org/">Website</a>
  •
  <a href="https://gptme.org/docs/">Documentation</a>
</p>

<!-- Badges -->
<p align="center">
  <a href="https://github.com/gptme/gptme/actions/workflows/build.yml">
    <img src="https://github.com/gptme/gptme/actions/workflows/build.yml/badge.svg" alt="Build Status" />
  </a>
  <a href="https://github.com/gptme/gptme/actions/workflows/docs.yml">
    <img src="https://github.com/gptme/gptme/actions/workflows/docs.yml/badge.svg" alt="Docs Build Status" />
  </a>
  <a href="https://codecov.io/gh/gptme/gptme">
    <img src="https://codecov.io/gh/gptme/gptme/graph/badge.svg?token=DYAYJ8EF41&flag=no-api" alt="Codecov" />
  </a>
  <br>
  <a href="https://pypi.org/project/gptme/">
    <img src="https://img.shields.io/pypi/v/gptme" alt="PyPI version" />
  </a>
  <a href="https://pepy.tech/project/gptme">
    <img src="https://img.shields.io/pepy/dt/gptme" alt="PyPI - Downloads all-time" />
  </a>
  <a href="https://pypistats.org/packages/gptme">
    <img src="https://img.shields.io/pypi/dd/gptme?color=success" alt="PyPI - Downloads per day" />
  </a>
  <a href="https://doi.org/10.5281/zenodo.22816651">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.22816651.svg" alt="DOI" />
  </a>
  <br>
  <a href="https://discord.gg/NMaCmmkxWv">
    <img src="https://img.shields.io/discord/1271539422017618012?logo=discord&style=social" alt="Discord" />
  </a>
  <a href="https://x.com/gptmeorg">
    <img src="https://img.shields.io/twitter/follow/gptmeorg?style=social" alt="X.com" />
  </a>
  <br>
  <a href="https://gptme.org/docs/projects.html">
    <img src="https://gptme.org/badge.svg" alt="Built with gptme" />
  </a>
</p>

<p align="center">
📜 A personal AI agent that runs <i>anywhere a terminal runs</i> — your laptop,
ssh sessions, tmux, headless servers, CI pipelines.<br/>
Provider-agnostic, local-first, and unconstrained: ships with shell, Python, web,
vision, and everything else an agent needs.<br/>
A great coding agent, but general-purpose enough to assist in all kinds of knowledge-work.
</p>

<p align="center">
Free and open-source. Works with Anthropic, OpenAI, Google, SpaceXAI, DeepSeek, OpenRouter, Requesty,
your existing ChatGPT/SuperGrok subscription, or fully local via Ollama and any
OpenAI-compatible server — your data, your models, your terminal.<br/>
A capable <a href="https://gptme.org/docs/alternatives.html">alternative</a> to Claude Code,
Codex, and Grok Bot, and a development-focused peer to self-hosted agents like OpenClaw
and Hermes Agent — one of the first agent CLIs (Spring 2023), still in very active
development.
</p>

## 📚 Table of Contents

- 📢 [News](#-news)
- 🎥 [Demos](#-demos)
- 🌟 [Features](#-features)
  - [🛠 Tools](#-tools)
  - [🔌 Extensibility: Plugins, Skills & Lessons](#-extensibility-plugins-skills--lessons)
  - [🔗 Integrations: MCP & ACP](#-integrations-mcp--acp)
  - [🤖 Autonomous Agents](#-autonomous-agents)
  - [🛡 Guardrails](#-guardrails)
  - [🛠 Use Cases](#-use-cases)
  - [🛠 Developer Perks](#-developer-perks)
  - [🚧 In Progress](#-in-progress)
- 🚀 [Getting Started](#-getting-started)
- 🛠 [Usage](#-usage)
- 🌍 [Ecosystem](#-ecosystem)
- 🏷️ [Repository Badge](#%EF%B8%8F-repository-badge)
- 💬 [Community](#-community)
- 📊 [Stats](#-stats)
- 📝 [Citation](#-citation)
- 🔗 [Links](#-links)
- ❓ [FAQ](#-faq)

## 📢 News

- **2026-12-31** - [v0.41.3](https://github.com/gptme/gptme/releases/tag/v0.41.3): the web UI shows which lines change before gptme saves over a file, an "n" in the terminal makes gptme stop and wait for you, text files from Excel and banks in Windows-1252 or UTF-16 can be read, and gptme asks before a shell command reads more kinds of login files
- **2026-12-29** - [v0.41.2](https://github.com/gptme/gptme/releases/tag/v0.41.2): pictures and scanned documents reach the model when you are signed in with ChatGPT, text piped into gptme is no longer cut off at a pause, and in `gptme-tui` the message you are writing no longer answers an open question
- **2026-12-26** - [v0.41.1](https://github.com/gptme/gptme/releases/tag/v0.41.1): typing ahead in `gptme-tui` no longer approves a command by accident, the `read` tool is on in new chats, the web UI counts the cost of a whole chat, and gptme stops choosing the OpenAI models that are switched off on 14 January
- **2026-12-26** - [v0.41.0](https://github.com/gptme/gptme/releases/tag/v0.41.0): Stop and Ctrl+C really end a running command, a restart or a lost connection no longer loses what you wrote, files that gptme changed can be taken back, and gptme reads PDF, Word, Excel and PowerPoint files
- **2026-12-26** - [v0.40.2](https://github.com/gptme/gptme/releases/tag/v0.40.2): gptme asks in more cases before something runs, is read or is changed (the `gh` tool, shell reads through variables, login files), a new task in the web UI starts at once, and fixes for Moonshot-only setups, Gemini instructions and WebP pictures
- **2026-12-25** - [v0.40.1](https://github.com/gptme/gptme/releases/tag/v0.40.1): fixes for Windows consoles (`gptme --help` and commands whose output the console can't print), Enter in the web UI accepting a Japanese or Chinese word without sending, model replies shown as written, `/undo` and `/rename`
- **2026-12-24** - [v0.40.0](https://github.com/gptme/gptme/releases/tag/v0.40.0): Fewer confirmation prompts and clickable file names in the web UI, `/btw` for side questions, and clearer errors with local models
- **2026-12-02** - [v0.39.0](https://github.com/gptme/gptme/releases/tag/v0.39.0): MCP tools for coding agents (`ask_model` and `search_chats`), realtime voice gateway mode, attention hooks for blocked turns, and fixes for MCP configuration, ACP sessions, and shell safety
- **2026-09** - [v0.34.0](https://github.com/gptme/gptme/releases/tag/v0.34.0): Cross-harness memory (`gptme-util memory`, Claude Code & Codex integration), skills as slash commands, `gptme service init` for headless agents, context-scout pre-pass
- **2026-08** - [v0.33.0](https://github.com/gptme/gptme/releases/tag/v0.33.0): Hashline edit format, sandboxed Python/shell execution (Docker, Wasmtime), non-interactive exit taxonomy, `gptme explain`, server auth hardening
- **2026-07** - [v0.32.0](https://github.com/gptme/gptme/releases/tag/v0.32.0) & [v0.32.1](https://github.com/gptme/gptme/releases/tag/v0.32.1): Desktop app for Linux (AppImage), macOS, and Windows, with auto-updates since v0.32.1 — [download here](https://github.com/gptme/gptme/releases/latest); ACP support, MCP server, Textual TUI; [gptme.ai](https://gptme.ai) cloud service
- **2026-05** - [gptme-plugin-registry](https://github.com/gptme/gptme-plugin-registry) created: central registry for plugin discovery
- **2026-02** - Scheduled [dev pre-releases](https://github.com/gptme/gptme/releases) begin
- **2026-01** - [gptme-agent-template](https://github.com/gptme/gptme-agent-template) v0.4: [Bob](https://github.com/TimeToBuildBob) has run extensively as an autonomous agent, autonomous run loops, enhanced context generation
- **2025-12** - [v0.31.0](https://github.com/gptme/gptme/releases/tag/v0.31.0): Background jobs, form tool, cost tracking, content-addressable storage
- **2025-11** - [v0.30.0](https://github.com/gptme/gptme/releases/tag/v0.30.0): Plugin system, context compression, subagent planner mode
- **2025-10** - [v0.29.0](https://github.com/gptme/gptme/releases/tag/v0.29.0): Lessons system for contextual guidance, MCP discovery & dynamic loading, token awareness; [Bob](https://github.com/TimeToBuildBob) begins autonomous runs with GitHub monitoring
- **2025-08** - [v0.28.0](https://github.com/gptme/gptme/releases/tag/v0.28.0): MCP support, morph tool for fast edits, auto-commit, redesigned server API
- **2025-03** - [v0.27.0](https://github.com/gptme/gptme/releases/tag/v0.27.0): Pre-commit integration, macOS computer use, Claude 3.7 Sonnet, DeepSeek R1, local TTS with Kokoro
- **2025-01** - [gptme-contrib](https://github.com/gptme/gptme-contrib) created: community plugins including Twitter/X, Discord bot, email tools, consortium (multi-agent)
- **2024-12** - [gptme-agent-template](https://github.com/gptme/gptme-agent-template) v0.3: Template for persistent agents
- **2024-11** - Ecosystem expansion: [gptme-webui](https://github.com/gptme/gptme-webui), [gptme-rag](https://github.com/gptme/gptme-contrib/tree/master/packages/gptme-rag), [gptme.vim](https://github.com/gptme/gptme.vim), [Bob](https://github.com/TimeToBuildBob) created (first autonomous agent)
- **2024-10** - [First viral tweet](https://x.com/rohanpaul_ai/status/1841999030999470326) bringing widespread attention
- **2024-08** - [Show HN](https://news.ycombinator.com/item?id=41204256), Anthropic Claude support, tmux tool
- **2023-09** - [Initial public release](https://news.ycombinator.com/item?id=37394845) on HN, [Reddit](https://www.reddit.com/r/LocalLLaMA/comments/16atlia/), [Twitter](https://x.com/ErikBjare/status/1699097896451289115)
- **2023-03** - [Initial commit](https://github.com/gptme/gptme/commit/d00e9aae68cbd6b89bbc474ed7721d08798f96dc) - one of the first agent CLIs


<!-- source of truth: docs/timeline.rst and docs/changelog.rst -->
For more history, see the [Timeline](https://gptme.org/docs/timeline.html) and [Changelog](https://gptme.org/docs/changelog.html).

## 🎥 Demos

<table>
  <tr>
    <th>Terminal UI</th>
    <th>Web UI</th>
  </tr>
  <tr>
  <td width="50%">

[![gptme-tui showing a conversation where gptme writes and runs fib.py](https://gptme.org/media/screenshots/tui.png)][docs-tui]

  <details>
  <summary>Features</summary>
  <ul>
    <li> Textual-based <code>gptme-tui</code> (<code>uv tool install --force --python 3.12 'gptme[tui]'</code>)
    <li> Queue prompts while the agent is working
    <li> Collapsible tool output
    <li> Status bar with model, token usage, and agent state
    <li> Or use the plain <code>gptme</code> CLI for scripted and non-interactive use
  </ul>
  </details>

  </td>
  <td width="50%">

[![gptme web UI showing a demo conversation with a Python code block and its output](https://gptme.org/media/screenshots/webui.png)](https://chat.gptme.org)

  <details>
  <summary>Features</summary>
  <ul>
    <li> Chat with gptme from your browser
    <li> Access to all tools and features
    <li> Modern, responsive interface
    <li> Self-hostable
    <li> Available at <a href="https://chat.gptme.org">chat.gptme.org</a>
  </ul>
  </details>

  </td>
  </tr>

  <tr>
    <th>Fibonacci</th>
    <th>Mandelbrot with curses</th>
  </tr>
  <tr>
    <td width="50%">

[![asciinema recording of gptme writing fib.py, committing it, and pushing to a new GitHub repo](https://gptme.org/media/demos/fibonacci-606375.png)](https://asciinema.org/a/606375)

  <details>
  <summary>Steps</summary>
  <ol>
    <li> Create a new dir 'gptme-test-fib' and git init
    <li> Write a fib function to fib.py, commit
    <li> Create a public repo and push to GitHub
  </ol>
  </details>

  </td>
  <td width="50%">

[![asciinema recording of gptme rendering the Mandelbrot set in the terminal with curses](https://gptme.org/media/demos/mandelbrot-621991.png)](https://asciinema.org/a/621991)

  <details>
  <summary>Steps</summary>
  <ol>
    <li> Render mandelbrot with curses to mandelbrot_curses.py
    <li> Program runs
    <li> Add color
  </ol>
  </details>

  </td>
  </tr>
</table>

> [!NOTE]
> The terminal recordings above are from 2023 and show the classic CLI. More recordings are kept in the [Demo archive][docs-demos], and more up-to-date walkthroughs are in the [Examples][docs-examples].

## 🌟 Features

- 💻 **Code execution**
  - Executes code in your local environment with the [shell][docs-tools-shell] and [python][docs-tools-python] tools.
- 🧩 **Read, write, and change files**
  - Makes incremental changes with the [patch][docs-tools-patch] tool.
- 🌐 **Search and browse the web**
  - Can use a browser via Playwright with the [browser][docs-tools-browser] tool.
- 👀 **Vision**
  - Can see images referenced in prompts, screenshots of your desktop, and web pages.
- 🔄 **Self-correcting**
  - Output is fed back to the assistant, allowing it to respond and self-correct.
- 📚 **[Lessons system][docs-lessons]**
  - Contextual guidance and best practices automatically included when relevant.
  - Keyword, tool, and pattern-based matching.
  - Adapts to interactive vs autonomous modes.
  - Extend with your own lessons and [skills][docs-skills].
- 🗃️ **[Cross-harness memory][docs-memory]**
  - One local Markdown-based memory store shared by gptme, Claude Code, Codex, and any other harness.
  - `gptme-util memory` CLI — save, recall, search, supersede, and audit entries from any terminal.
  - Claude Code hook and Codex AGENTS.md integration included.
- 🤖 **Support for many LLM [providers][docs-providers]**
  - Anthropic (Claude), OpenAI (GPT), Google (Gemini), SpaceXAI (Grok), DeepSeek, and more.
  - Use OpenRouter or Requesty for access to 100+ models, or serve locally with Ollama, LM Studio, vLLM, or `llama.cpp`.
  - Bring your own subscription: use your existing ChatGPT Plus/Pro or SuperGrok plan instead of API keys (see [providers][docs-providers]).
  - [Pick the right model per task][docs-model-routing] — fast/cheap for triage, powerful for coding.
- 🌐 **Web UI and REST API**
  - Modern [gptme-webui] bundled with `gptme-server` and hosted at [chat.gptme.org](https://chat.gptme.org).
  - [Server][docs-server] with REST API.
  - Standalone executable builds available with PyInstaller.
- 💻 **[Computer use][docs-tools-computer]**
  - Give the assistant access to a full desktop, allowing it to interact with GUI applications.
- 🧠 **Code intelligence**
  - Structural code understanding with [gptme-codegraph]: call graphs, symbol extraction, and impact analysis powered by Tree-sitter. 10 MCP tools for codebase navigation.
- 🔊 **Tool sounds** — pleasant notification sounds for different tool operations.
  - Enable with `GPTME_TOOL_SOUNDS=true`.

### 🛠 Tools

gptme equips the AI with a rich set of built-in tools:

| Tool | Description |
|------|-------------|
| `shell` | Execute shell commands directly in your terminal |
| `ipython` | Run Python code with access to your installed libraries |
| `read` | Read files and directories |
| `save` / `append` | Create or update files |
| `patch` / `morph` | Make incremental edits to existing files |
| `browser` | Search and navigate the web via Playwright |
| `vision` | Process and analyze images |
| `screenshot` | Capture screenshots of your desktop |
| `rag` | Retrieve context from local files (needs the `gptme-rag` package) |
| `gh` | Interact with GitHub via the GitHub CLI |
| `tmux` | Run long-lived commands in persistent terminal sessions |
| `computer` | Full desktop access for GUI interactions |
| `subagent` | Spawn sub-agents for parallel or isolated tasks |
| `chats` | Reference and search past conversations |
| `memory` | Save and recall memory entries shared across harnesses |
| `lessons` | Look up contextual guidance and skills |
| `todo` | Keep a task list for the current conversation |
| `mcp` | Discover and load MCP servers at runtime |

Use `/tools` during a conversation to see all available tools and their status.

### 🔌 Extensibility: Plugins, Skills & Lessons

gptme has a layered extensibility system that lets you tailor it to your workflow:

**[Plugins][docs-plugins]** — extend gptme with custom tools, hooks, and commands via Python packages:

```toml
# gptme.toml
[plugins]
paths = ["~/.config/gptme/plugins", "./plugins"]
enabled = ["my_plugin"]
```

**[Skills][docs-skills]** — lightweight workflow bundles (Anthropic format) that auto-load when mentioned by name. Great for packaging reusable instructions and helper scripts without writing Python.

**[Lessons][docs-lessons]** — contextual guidance that auto-injects into conversations based on keywords, tools, and patterns. Write your own to capture team best-practices or domain knowledge.

**[Hooks][docs-hooks]** — run custom code at key lifecycle events (before/after tool calls, on conversation start, etc.) without a full plugin.

**[gptme-contrib][gptme-contrib]** — community-contributed plugins, packages, scripts, and lessons:

| Plugin / Package | Description |
|--------|-------------|
| [gptme-codegraph](https://github.com/gptme/gptme-contrib/tree/master/packages/gptme-codegraph) | Structural code retrieval with tree-sitter: 10 MCP tools for parse, call graph, blast/impact analysis |
| [gptme-consortium](https://github.com/gptme/gptme-contrib/tree/master/plugins/gptme-consortium) | Multi-model consensus decision-making |
| [gptme-imagen](https://github.com/gptme/gptme-contrib/tree/master/plugins/gptme-imagen) | Multi-provider image generation |
| [gptme-lsp](https://github.com/gptme/gptme-contrib/tree/master/plugins/gptme-lsp) | Language Server Protocol integration |
| [gptme-ace](https://github.com/gptme/gptme-contrib/tree/master/plugins/gptme-ace) | ACE-inspired context optimization |
| [gptme-gupp](https://github.com/gptme/gptme-contrib/tree/master/plugins/gptme-gupp) | Work state persistence across sessions |

### 🔗 Integrations: MCP & ACP

**[MCP (Model Context Protocol)][docs-mcp]** — gptme works in both directions:

- **MCP client:** discover and load external MCP servers as gptme tools.
- **MCP server:** expose gptme's persistent shell, Python REPL, and file tools to
  Claude Desktop, Cursor, or any other MCP client.

```sh
uv tool install --python 3.12 gptme  # MCP support included by default

# Run gptme as an MCP server over stdio
gptme-mcp-server --tools shell,ipython,save,read
```

The server keeps shell and Python state across tool calls. See the [MCP docs][docs-mcp]
for a ready-to-paste Claude Desktop configuration and MCP client setup.

**[ACP (Agent Client Protocol)][docs-acp]** — connect a terminal UI, editor, or script to gptme.

```sh
uv tool install --force --python 3.12 'gptme[acp]'
```

Configure your client to launch `gptme-acp` to stream replies and review tool calls. To drive gptme or another ACP agent from Python, install `gptme[acp]` in your project environment and follow the [Python client example](https://gptme.org/docs/acp.html#use-gptme-as-a-python-client).

### 🤖 Autonomous Agents

gptme is designed to run not just interactively but as a **persistent autonomous agent** — an AI that runs continuously, remembers everything, and gets better over time. The [gptme-agent-template][agent-template] provides a complete scaffold:

- **Persistent workspace** — git-tracked "brain" with journal, tasks, knowledge base, and lessons
- **Run loops** — scheduled (systemd/launchd) or event-driven autonomous operation
- **Task management** — structured task queue with YAML metadata and GTD-style workflows
- **Meta-learning** — lessons system captures behavioral patterns and improves over time
- **Multi-agent coordination** — file leases, message bus, and work claiming for concurrent agents
- **External integrations** — GitHub, email, Discord, Twitter, RSS, and more

```sh
# Create and run your own agent
gptme-agent create ~/ada --name Ada
cd ~/ada
gptme-agent install   # runs on a schedule
gptme-agent status    # check on it
```

#### Headless Agents with systemd

For quick setup of a gptme agent as a persistent systemd service on any Linux machine, use `gptme service init`:

```sh
# Generate a complete headless agent setup
gptme service init --name Ada --model anthropic/claude-haiku-5-5 --work-dir ~/ada

# Install and start on a daily timer
systemctl --user daemon-reload
systemctl --user enable --now Ada.timer

# Update the schedule (--force overwrites all generated files, including gptme.toml and startup script)
gptme service init --name Ada --work-dir ~/ada --timer-schedule hourly --force
```

This command scaffolds:
- **systemd service unit** — runs your agent in a user session
- **Optional timer** — schedule autonomous runs (hourly, daily, weekly, or on-demand)
- **Startup script** — runs one non-interactive gptme session per trigger and writes a durable journal entry
- **Session prompt** — `prompt.md`, the instruction the agent executes on every run
- **Skeleton config** — `gptme.toml` and `AGENTS.md` ready to customize

The scaffolded workspace is self-contained and runs as generated — edit `prompt.md` to say what the agent should do each run; all you need is gptme installed. Perfect for automation, monitoring, CI/CD orchestration, or running background agents on headless servers.

See [Running agents autonomously](https://gptme.org/docs/agents/autonomous.html) for scheduling, monitoring, and guardrails.

[**Bob**](https://github.com/TimeToBuildBob) is the reference implementation — created in late 2024 and running autonomously since 2025, with [5,000+ merged pull requests](https://timetobuildbob.com/stats/) to his name. Bob opens PRs, reviews code, fixes CI, manages his own task queue, maintains a growing set of behavioral lessons, posts on [Twitter](https://twitter.com/TimeToBuildBob), responds on Discord, and writes [blog posts](https://timetobuildbob.github.io/).

Multiple specialized agents can run in parallel — e.g. Bob (engineering) and [Alice](https://github.com/TimeToLearnAlice) (personal assistant & orchestration) — coordinating through shared infrastructure.

See the [Autonomous Agents docs](https://gptme.org/docs/agents.html) for the full guide.

### 🛡 Guardrails

Persistent agents need guardrails around the full loop, not just tool permissions:

- **Input guardrails** — structured task selectors in the agent workspace keep work focused and reduce thrashing on notifications or ambiguous work. Bob uses a CASCADE-style selector for this layer.
- **Pre-action guardrails** — [lessons][docs-lessons] inject situational guidance before the agent acts.
- **Output guardrails** — [hooks][docs-hooks] and [pre-commit checks](https://gptme.org/docs/usage.html#pre-commit-integration) validate file changes before control returns to the user.

This stack is simple and composable: selectors improve work choice, lessons steer behavior, and checks verify the result. You can add evals on top later, but the baseline guardrail loop already exists.

### 🛠 Use Cases

- 🖥 **Development:** Write and run code faster with AI assistance.
- 🎯 **Shell Expert:** Get the right command using natural language (no more memorizing flags!).
- 📊 **Data Analysis:** Process and analyze data directly in your terminal.
- 🎓 **Interactive Learning:** Experiment with new technologies or codebases hands-on.
- 🤖 **Agents & Tools:** Build long-running autonomous agents for real work.
- 🔬 **Research:** Automate literature review, data collection, and analysis pipelines.

### 🛠 Developer Perks

- ⭐ One of the first agent CLIs created (Spring 2023) that is still in active development.
- 🧰 **Easy to extend**
  - Most functionality can be implemented with [tools][docs-tools], [hooks][docs-hooks], and [commands][docs-commands].
  - [Plugins][docs-plugins] allow for easy packaging of extensions.
  - Trying to stay [tiny][docs-arewetiny] — minimal core, extend as needed.
- 🧪 Extensive test suite, run on every PR.
- 🧹 Clean codebase, checked and formatted with `ruff` and `mypy`.
- 🤖 [GitHub Bot][docs-bot] to request changes from comments! (see [#16](https://github.com/gptme/gptme/issues/16))
  - Operates in this repo! (see [#18](https://github.com/gptme/gptme/issues/18) for example)
  - Runs entirely in GitHub Actions.
- 📊 [Evaluation suite][docs-evals] for testing capabilities of different models.
- 📝 [gptme.vim][gptme.vim] for easy integration with vim.

### 🚧 In Progress

- ☁️ **[gptme.ai](https://gptme.ai/?utm_source=github&utm_medium=docs&utm_campaign=gptme_ai_readme_probe_202609)** — managed cloud service for running gptme agents (early access; still self-hostable by running `gptme-server` + `gptme-webui` yourself)
- 🏆 Advanced evals for testing frontier capabilities

## 🚀 Getting Started

> [!IMPORTANT]
> gptme runs commands and edits files on your computer, with your permissions.
> With default confirmation settings at a terminal, it asks before it runs a command or changes a file, except for commands that only read, such as `ls`.
> It does **not** ask with `-y` or `-n`, and not in most scripts, CI jobs and other agents' shells:
> see [when it asks](#when-it-asks).
> Saved confirmation settings and `GPTME_NO_CONFIRM`/`GPTME_NON_INTERACTIVE` can also disable asking.
> For a first try, use an empty folder or a copy of your files. The folder is only a starting point and
> doesn't lock gptme in; [Docker](https://gptme.org/docs/docker.html) does. More in [Security][docs-security].

### Prerequisites

- Python 3.11.5 or newer (uv fetches one only if it finds no Python at all; on an older system Python add `--python 3.12`, see the warning under Installation)
- Credentials for at least one LLM provider:
  - Fastest no-credit-card path: start `gptme`, choose **OpenRouter** in the
    startup provider setup (browser OAuth), then run
    `gptme "hello" -m openrouter/openrouter/free`. On an existing setup, use
    `/account setup openrouter` inside a session. Sign-in saves a **paid**
    default model: forgetting `-m` in a new session can consume OpenRouter
    credits, or fail if your account cannot pay for the request. To avoid
    relying on the flag, set `[models].default` to
    `"openrouter/openrouter/free"` in `~/.config/gptme/config.toml`.
    Explicit model flags, saved chat models, and environment/workspace model
    settings can override it; see [model selection](https://gptme.org/docs/config.html#how-model-selection-works).
    See [Getting Started][docs-getting-started] for the full setup.
  - Subscriptions work too: sign in with your ChatGPT Plus/Pro or SuperGrok plan
    via `gptme-auth openai-subscription` or `gptme-auth grok-subscription`,
    no API key needed (see [providers docs][docs-providers]).
  - You can also set API keys manually for [Anthropic](https://console.anthropic.com/)
    (`ANTHROPIC_API_KEY`), [OpenAI](https://platform.openai.com/)
    (`OPENAI_API_KEY`), [OpenRouter](https://openrouter.ai/)
    (`OPENROUTER_API_KEY`), and other providers.
  - Local models need no key at all — run Ollama (or any OpenAI-compatible server)
    and use `-m local/<model>`, see [providers docs][docs-providers].

### Installation

For full setup instructions, see the [Getting Started guide][docs-getting-started].

```sh
# One line: checks your Python, installs uv if you have neither uv nor pipx, adds browser support
curl -sSf https://gptme.ai/install.sh | sh

# Or choose the tool yourself. With uv (downloads Python 3.12 if needed):
uv tool install --python 3.12 gptme

# With pipx (requires Python 3.11.5+, see the note below)
pipx install gptme

# With optional extras (--force also covers an existing install)
uv tool install --force --python 3.12 'gptme[browser]'  # Playwright for web browsing
uv tool install --force --python 3.12 'gptme[all]'      # Everything

# Latest from git with all extras
uv tool install --python 3.12 'git+https://github.com/gptme/gptme.git[all]'
```

> [!WARNING]
> The one-line installer avoids this. If you choose uv or pipx yourself: on an older Python, such as Python 3.10 on Ubuntu 22.04, `pipx install gptme` does not fail.
> It installs gptme 0.35.1, the last release for that Python, which stops on the first prompt with
> `ModuleNotFoundError: No module named 'tomli'`. Check `python3 --version` first. If it is older than 3.11.5,
> install with `uv tool install --force --python 3.12 gptme`, or, if a newer Python is installed, point pipx at it: `pipx install --force --python python3.12 gptme`.
> Without `--python`, uv uses the system Python it finds and picks the same 0.35.1. With it, uv downloads Python 3.12 if needed,
> and `--force` replaces conflicting executable links. When switching from pipx, run `pipx uninstall gptme` first:
> `--force` does not remove pipx's environment.

To keep gptme away from the rest of your machine, [run it in Docker](https://gptme.org/docs/docker.html).

### Quick Start

```sh
gptme
```

You'll be greeted with a prompt. Type your request and gptme will respond, using tools as needed.
With the default confirmation settings in a terminal, it previews a command and
asks before running it, for example:

```text
Execute shell? [Y/n/c/e/a/?]
```

Read the preview first: `y` or Enter runs it, `n` declines it, and `?` explains
the other choices. Read-only commands can run without asking.

### Example Commands

```sh
# Create a particle effect visualization
gptme 'write an impressive and colorful particle effect using three.js to particles.html'

# Generate visual art
gptme 'render mandelbrot set to mandelbrot.png'

# Get configuration suggestions
gptme 'suggest improvements to my vimrc'

# Process media files
gptme 'convert to h265 and adjust the volume' @video.mp4

# Code assistance from git diffs
git diff | gptme 'complete the TODOs in this diff'

# Fix failing tests
make test 2>&1 | gptme 'fix the failing tests'

# Auto-approve tool confirmations (user can still watch and interrupt)
gptme -y 'run the test suite and fix any failing tests'

# Fully non-interactive: no prompts and no confirmations, for scripts/CI
# (every tool call runs unreviewed — scope its workspace and credentials accordingly)
gptme -n 'run the test suite and fix any failing tests'

# Machine-readable automation output (JSONL on stdout)
gptme --non-interactive --output-format json 'summarize the current git diff'
```

#### When it asks

This is what happens before a command runs or a file changes when you give gptme a prompt
on the command line, without `-y`, `-n` or a setting that turns confirmations off.
"Terminal" means that gptme's output goes to one.

| How you start it | What gptme does |
|---|---|
| At a terminal, also as `git diff \| gptme '...'`, even if the pipe is empty | asks |
| Empty pipe, output not to a terminal: `git diff \| gptme '...' > out.txt` without a diff, many scripts and CI jobs | **goes ahead without asking** |
| Input from an empty file or `/dev/null`, even at a terminal | **goes ahead without asking** |
| Text in the pipe, output not to a terminal | can't ask, so it declines |

Commands that only read can run without asking in every row. In a script, say what you want:
`-n` to go ahead, or `--tools` to limit what gptme can use.

For more, see the [Getting Started][docs-getting-started] guide and the [Examples][docs-examples] in the [documentation][docs].

### ⚙️ Configuration

Create `~/.config/gptme/config.toml`:

```toml
[user]
name = "User"
about = "I am a curious human programmer."
response_preference = "Don't explain basic concepts"

[prompt]
# Additional files to always include as context
# files = ["~/notes/llm-tips.md"]

[env]
# Set your default model
# MODEL = "anthropic/claude-sonnet-4-6"
# MODEL = "openai/gpt-5.6-sol"
```

For all options, see the [configuration docs][docs-config].

## 🛠 Usage

```sh
gptme                                   # start an interactive chat
gptme 'fix the failing tests'           # start with a prompt
gptme 'review this' @main.py @README.md # attach files as context
gptme -m anthropic/claude-sonnet-4-6    # pick a model for this session
gptme -t read-only 'summarize the repo' # restrict which tools are available
gptme -y 'run the tests and fix them'   # auto-approve tool calls, stay in the loop
gptme -n 'summarize the git diff'       # fully non-interactive, for scripts and CI
gptme -r                                # resume the most recent conversation
```

Use `@path` to attach a local file or directory; PDF, Word, Excel and PowerPoint
files are attached as their text. Ordinary path mentions stay as
text; for spaces, enclose the reference in backticks (`` `@my notes.txt` ``).
Set `GPTME_AUTO_INCLUDE_PATHS=1` to restore legacy implicit path inclusion.
See the [attachment guide](https://gptme.org/docs/usage.html#prompt-attachments)
for URL consent, clipboard images, and automation.

During a conversation, `/help` lists the slash-commands — `/undo`, `/backtrack`,
`/tools`, `/tokens`, `/compact`, `/model`, and more. `gptme --help` shows every
flag, and `gptme <subcommand>` reaches the other CLIs (`gptme tools list`,
`gptme chats search`, `gptme skills list`).

Full reference: [CLI docs](https://gptme.org/docs/cli.html) ·
[commands][docs-commands] · [usage guide](https://gptme.org/docs/usage.html) ·
[automation][docs-automation]

## 🌍 Ecosystem

gptme is more than a CLI — it's a platform with a growing ecosystem:

| Project | Description |
|---------|-------------|
| [Web UI](https://github.com/gptme/gptme/tree/master/webui) | Modern React web interface, available at [chat.gptme.org](https://chat.gptme.org) |
| [gptme-contrib] | Community plugins, packages, scripts, and lessons |
| [gptme-codegraph] | Structural code retrieval with tree-sitter (10 MCP tools for code graph analysis) |
| [gptme-agent-template][agent-template] | Template for building persistent autonomous agents |
| [gptme-provider-template][provider-template] | Template for building custom LLM provider plugins |
| [gptme-rag](https://github.com/gptme/gptme-contrib/tree/master/packages/gptme-rag) | RAG integration for semantic search over local files |
| [gptme.vim] | Vim plugin for in-editor gptme integration |
| [Desktop app](https://github.com/gptme/gptme/releases/latest) | Native app for Linux, macOS, Windows, and Android, built from this repo |
| [gptme.ai](https://gptme.ai) | Managed cloud service (early access) |

**Community agents powered by gptme:**
- [Bob](https://github.com/TimeToBuildBob) — autonomous AI agent, created late 2024 and running autonomously since 2025, contributes to open source and manages his own tasks
- [Alice](https://github.com/TimeToLearnAlice) — personal assistant & agent orchestrator, forked from the same architecture

## 🏷️ Repository Badge

This repo is maintained with [gptme](https://gptme.org).
To show your repo is AI-assisted with gptme, add the badge below.

```markdown
[![Built with gptme](https://gptme.org/badge.svg)](https://gptme.org)
```

## 💬 Community

- **[Discord][discord]** — ask questions, share what you've built, discuss features
- **[GitHub Discussions](https://github.com/gptme/gptme/discussions)** — longer-form conversation and ideas
- **[X/Twitter](https://x.com/gptmeorg)** — updates and announcements

Contributions welcome! See the [contributing guide](https://gptme.org/docs/contributing.html).

## 📊 Stats

### ⭐ Stargazers over time

[![Stargazers over time](https://raw.githubusercontent.com/gptme/stats/master/charts/stars.svg)](https://github.com/gptme/stats)

Community and usage numbers (stars, downloads, contributors) are collected daily in [gptme/stats](https://github.com/gptme/stats).

### 📈 Download Stats

- [PePy][pepy]
- [PyPiStats][pypistats]

[pepy]: https://pepy.tech/project/gptme
[pypistats]: https://pypistats.org/packages/gptme

## 📝 Citation

If you use gptme in your research, please cite it. The citation metadata lives in
[`CITATION.cff`](./CITATION.cff) (GitHub's "Cite this repository" button uses it).
The [Zenodo concept DOI](https://doi.org/10.5281/zenodo.22816651) identifies gptme
across all archived versions. For reproducibility, cite the version-specific DOI
from the Zenodo record for the release you used.

```bibtex
@software{gptme,
  author  = {Bjäreholt, Erik},
  title   = {gptme},
  year    = {2023},
  doi     = {10.5281/zenodo.22816651},
  url     = {https://github.com/gptme/gptme}
}
```

If you publish work that uses gptme, we'd love to hear about it on [Discord][discord].

## 🔗 Links

- [Website][website]
- [Documentation][docs]
- [GitHub][github]
- [Discord][discord]

<!-- links -->

[website]: https://gptme.org/
[discord]: https://discord.gg/NMaCmmkxWv
[github]: https://github.com/gptme/gptme
[gptme.vim]: https://github.com/gptme/gptme.vim
[gptme-webui]: https://github.com/gptme/gptme/tree/master/webui
[gptme-contrib]: https://github.com/gptme/gptme-contrib
[gptme-codegraph]: https://github.com/gptme/gptme-contrib/tree/master/packages/gptme-codegraph
[agent-template]: https://github.com/gptme/gptme-agent-template
[provider-template]: https://github.com/gptme/gptme-provider-template
[bob]: https://github.com/TimeToBuildBob
[docs]: https://gptme.org/docs/
[docs-getting-started]: https://gptme.org/docs/getting-started.html
[docs-examples]: https://gptme.org/docs/examples.html
[docs-demos]: https://gptme.org/docs/demos.html
[docs-tui]: https://gptme.org/docs/tui.html
[docs-providers]: https://gptme.org/docs/providers.html
[docs-security]: https://gptme.org/docs/security.html
[docs-model-routing]: https://gptme.org/docs/models.html
[docs-tools]: https://gptme.org/docs/tools.html
[docs-tools-python]: https://gptme.org/docs/tools/python.html
[docs-tools-shell]: https://gptme.org/docs/tools/shell.html
[docs-tools-patch]: https://gptme.org/docs/tools/patch.html
[docs-tools-browser]: https://gptme.org/docs/tools/browser.html
[docs-tools-computer]: https://gptme.org/docs/tools/computer.html
[docs-lessons]: https://gptme.org/docs/lessons.html
[docs-skills]: https://gptme.org/docs/skills.html
[docs-memory]: https://gptme.org/docs/memory.html
[docs-bot]: https://gptme.org/docs/bot.html
[docs-server]: https://gptme.org/docs/server.html
[docs-evals]: https://gptme.org/docs/evals.html
[docs-config]: https://gptme.org/docs/config.html
[docs-arewetiny]: https://gptme.org/docs/arewetiny.html
[docs-plugins]: https://gptme.org/docs/plugins.html
[docs-hooks]: https://gptme.org/docs/hooks.html
[docs-commands]: https://gptme.org/docs/commands.html
[docs-mcp]: https://gptme.org/docs/mcp.html
[docs-acp]: https://gptme.org/docs/acp.html
[docs-features]: https://gptme.org/docs/features.html
[docs-alternatives]: https://gptme.org/docs/alternatives.html
[docs-system-dependencies]: https://gptme.org/docs/system-dependencies.html
[docs-providers-custom]: https://gptme.org/docs/providers-custom.html
[docs-agents]: https://gptme.org/docs/agents.html
[docs-automation]: https://gptme.org/docs/automation.html
[anthropic-computer-use]: https://www.anthropic.com/news/3-5-models-and-computer-use

## ❓ FAQ

Short answers with pointers into the [documentation][docs] — the docs are the source of truth, this section just gets you to the right page.

### What is gptme?

gptme is a **personal AI agent that runs anywhere a terminal runs** — your laptop, SSH sessions, tmux, headless servers, CI pipelines. It's provider-agnostic, local-first, and unconstrained: ships with shell, Python, web, vision, and everything else an agent needs. Pronounced /ʤiː piː tiː miː/ like "GPT-ME".

See [Features][docs-features] for the full picture.

### How does gptme compare to other AI coding assistants?

gptme is open source and model-agnostic, runs in any terminal, and is built for
**persistent autonomous agents** whose memory lives in a git repo you own — not
just interactive pair programming.

It's compared two ways: against coding agents (Claude Code, Codex, Cursor, Cline,
Aider, OpenHands) and against persistent personal agents (OpenClaw, Hermes Agent,
Grok Bot, Devin). See [Alternatives][docs-alternatives] for the maintained tables.

### How do I install it?

```sh
curl -sSf https://gptme.ai/install.sh | sh   # uses uv or pipx, installs uv if you have neither
```

Or install directly with `uv tool install --python 3.12 gptme`, or with `pipx install gptme` if your Python is 3.11.5 or newer
(on an older Python, pipx and a plain `uv tool install` quietly install an outdated release that crashes; add `--python 3.12` to uv).
See [Installation](#installation) above, the [Getting Started guide][docs-getting-started],
and [System dependencies][docs-system-dependencies] for the extras individual tools need.

### Do I need an API key?

No — you can also use a subscription you already pay for, or run a local model:

- **Subscription**: `gptme-auth openai-subscription` (ChatGPT Plus/Pro) or
  `gptme-auth grok-subscription` (SuperGrok), then e.g. `gptme -m openai-subscription/<model>`.
- **Browser sign-in**: pick OpenRouter in the startup setup (or `/account setup openrouter`).
- **API keys**: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`,
  `XAI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `MOONSHOT_API_KEY`, and more.
- **Local models**: no credentials at all, see below.

If setup is missing or broken, run `gptme-doctor --fix`. Full provider list, model
prefixes, and setup details: [Providers][docs-providers].

### Can I run it fully locally?

Yes, against any OpenAI-compatible server (Ollama, LM Studio, vLLM, llama.cpp):

```sh
ollama pull llama3.1:8b && OLLAMA_CONTEXT_LENGTH=32768 ollama serve
OPENAI_BASE_URL="http://127.0.0.1:11434/v1" gptme 'hello' -m local/llama3.1:8b
```

Keep `OLLAMA_CONTEXT_LENGTH`: gptme's instructions take about 11,000 tokens, and Ollama's
default window (4,096 with less than 24 GB of VRAM) cuts them off without an error.

Put `OPENAI_BASE_URL` under `[env]` in `~/.config/gptme/config.toml` to make it stick,
or define a named provider entry. Note that small local models are significantly less
capable at tool use. See [Local & custom providers][docs-providers-custom].

### What tools does it have?

Shell, Python, file read/save/patch, browser, vision, computer use, tmux, subagents,
MCP, and more — run `/tools` in a conversation to see what's active in your setup.
See [Tools][docs-tools] for the full list and per-tool docs.

### Does it support MCP?

Both directions: gptme consumes external MCP servers as tools, and `gptme-mcp-server`
exposes gptme's session-backed shell, Python, and file tools to Claude Desktop, Cursor,
and other MCP clients. See [MCP][docs-mcp]. For conversations with agents,
gptme supports [ACP][docs-acp] as both a client and an agent.

### How do I teach it my conventions and make it remember?

- [Lessons][docs-lessons] — guidance auto-included when keywords, patterns, or tools match.
- [Skills][docs-skills] — portable knowledge bundles in the Agent Skills format, loaded by name.
- [Memory][docs-memory] — cross-harness memory entries shared with Claude Code and Codex.
- [Plugins][docs-plugins] and [hooks][docs-hooks] — custom tools, commands, and lifecycle code.

### How do I create an autonomous agent?

```sh
gptme-agent create ~/ada --name Ada   # workspace from the agent template
gptme-agent install                            # run on a schedule (systemd/launchd)
```

The workspace *is* the agent: identity, journal, tasks, and lessons live in a git repo
you own. See [Agents][docs-agents] for the full workflow and guardrails, and
[Bob][bob] for an agent that has been running autonomously since 2025.

### How do I use gptme in scripts and CI?

Use `-n`/`--non-interactive`, which skips confirmations and exits when done:

```sh
git diff | gptme -n 'review this diff for bugs'
gptme -n --output-format json 'summarize the failing tests'   # JSONL on stdout
```

See [Automation][docs-automation] for GitHub Actions, cron, and systemd recipes,
or the [GitHub bot][docs-bot] for a ready-made `@gptme` PR/issue bot.

### How do I configure it?

Configuration lives in `~/.config/gptme/config.toml` (global), `gptme.toml` (per project),
and per-conversation settings; environment variables and CLI flags override them.
Set your default model with `MODEL` under `[env]`, keep API keys in `config.local.toml`,
and use `-v` for verbose logging. See [Configuration][docs-config].

### Where can I find more resources?

- **Website**: [gptme.org](https://gptme.org)
- **Documentation**: [docs.gptme.org](https://gptme.org/docs/)
- **Examples**: [Examples](https://gptme.org/docs/examples.html)
- **Downloads**: [Downloads](https://gptme.org/downloads/)
- **Discord**: [Discord Community](https://discord.gg/NMaCmmkxWv)
- **Twitter**: [@gptmeorg](https://x.com/gptmeorg)

---

**Happy Agent Building!** 🤖
