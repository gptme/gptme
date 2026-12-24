# gptme Chrome Extension

Chat with your own gptme server in the browser's side panel, and ask about text
you select on a page.

It works in Chrome and other Chromium browsers with a side panel. Firefox refuses
it: it has neither the side panel API nor background service workers. The
extension is in no store and no release yet, so you build it yourself.

## Install

You need Node.js and a clone of this repository.

```bash
cd webui
npm ci
cd extension
npm ci
./build.sh
```

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and choose `webui/extension/dist/`.
3. Pin gptme from the puzzle-piece menu.

## Connect

1. Start the server: `gptme-server` (install it with `pipx install 'gptme[server]'`).
2. Run `gptme-server token` and copy the token.
3. Click the gptme icon, then the gear in the panel, paste the token and save.

The panel connects by itself. Without `GPTME_SERVER_TOKEN`, the server makes a new
token at each start; set the variable to keep one token.

## Use

- Select text on a page. The panel shows it above the chat and sends it with your
  next question, once. The ✕ drops it.
- Nothing else of the page is sent: not its text, title or address. Paste a link if
  gptme should read the whole page.
- A tool call waits for your **Run** or **Skip**.
- Closing the panel doesn't stop an answer. Open it again to see the rest.

Selecting text doesn't work on the browser's own pages, in the Chrome Web Store and
in PDFs, because extensions can't read those. The chat still works there.

## Permissions

| Permission | Why |
|---|---|
| Read data on all websites (content script) | Sees the text you select. It goes to the panel, and to your server when you ask. |
| `storage` | Keeps the server address and token. |
| `sidePanel` | Opens the panel. |
| `localhost` | Talks to the server. |

## Architecture

```
webui/extension/
├── manifest.json         # MV3 manifest
├── background.ts         # Service worker: GptmeClient + message bus
├── content/content.ts    # Selection capture content script
├── options/              # Options page (server URL, API key)
├── build.sh             # Build script
└── tsconfig.json        # Extension-specific TS config

webui/
├── panel.html            # Entry point for extension side panel
├── src/panel.tsx         # React entry point → ExtensionChat
├── src/components/ExtensionChat.tsx  # Chat UI component
└── vite.config.ts        # Multi-entry build (main + panel)
```

The extension reuses the webui's Vite build for the side panel (React, shared
components) while keeping the service worker and content script as standalone
TypeScript compiled with esbuild (no React needed in the background).

## Development

```bash
# Terminal 1: gptme server
uv run gptme-server

# Terminal 2: rebuild on every change
cd webui/extension
./build.sh --watch
```

After a change, reload the extension in `chrome://extensions` and open the panel
again. `panel.html` can't run outside the extension: it needs the `chrome` APIs.
