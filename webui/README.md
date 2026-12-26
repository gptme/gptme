# gptme-webui

A fancy web UI for [gptme][gptme].

## Features

- Chat with LLMs using gptme, just like in the CLI, but with a fancy UI
- Generate responses and run tools by connecting to gptme-server instances
- **Multi-backend**: connect to multiple servers simultaneously and see all conversations in a unified view
- Read bundled demo conversations without running gptme locally (useful for sharing)

### Reviewing messages during a voice call

With an operator-enabled sidecar, a proposed session message follows the call
as you browse. Verify the operator, host, target and text before choosing
**Queue message**. A queued note may not have been read yet. If the connection
drops before confirmation, check the target session before retrying.

![Voice message review panel with a synthetic target](docs/voice-session-review.png)

## Deployment Modes

The web UI is used in several different configurations:

| Mode | Description | Server |
|------|-------------|--------|
| **Local dev** | Run alongside `gptme-server` for local development | `http://127.0.0.1:5700` |
| **Desktop app** | Bundled in [gptme-tauri](https://github.com/gptme/gptme-tauri) as a native desktop app | Local gptme-server embedded |
| **Hosted (open)** | Hosted at [chat.gptme.org](https://chat.gptme.org/) — bring your own server | User-configured |
| **Cloud** | Managed service at [gptme.ai](https://gptme.ai) — no server setup needed | Auto-discovered instance URL via the `gptme.ai` auth flow |
| **Custom remote** | Connect to remote servers (VMs, workstations, agent instances) | User-configured |

All modes use the same codebase. The multi-backend feature lets you connect to several of these simultaneously.

### Running locally

```sh
cd webui
npm i
npm run dev       # starts at http://localhost:5701

# in another terminal
pipx install --force 'gptme[server]'
gptme-server --cors-origin='http://localhost:5701'
```

### Using the hosted UI with your own server

The **Hosted (open)** mode at [chat.gptme.org](https://chat.gptme.org/) is a
static frontend that connects to a server you run. It comes pre-configured to
talk to a local server at `http://127.0.0.1:5700` (see [Pre-configured
servers](#pre-configured-servers)), so you only need to start one:

```sh
pipx install --force 'gptme[server]'
gptme-server --cors-origin='https://chat.gptme.org'
```

The `--cors-origin` must match the origin you load the UI from. Pointing the
hosted UI at a server started without it (or with only the local-dev origin
`http://localhost:5701`) fails with a browser CORS error and a "server may not
allow requests from this origin" message in the console — the server is
reachable, it just rejects the cross-origin request. Pass a comma-separated
list to allow several origins at once.

## Multi-Backend Support

The web UI can connect to multiple gptme servers at once, showing conversations from all connected servers in a unified sidebar.

### Pre-configured servers

One server is pre-configured out of the box:

| Name | URL | Description |
|------|-----|-------------|
| **Local** | `http://127.0.0.1:5700` | Your local gptme-server |

Additional servers (including cloud instances) can be added in **Settings > Servers** (e.g. agent VMs, remote workstations). Cloud servers are registered automatically when you complete the auth flow at gptme.ai.

### How it works

- **Unified conversation list**: When connected to multiple servers, conversations from all servers are merged into one sorted list in the sidebar.
- **Server labels**: Each conversation shows a small label indicating which server it's from — but only when conversations from 2+ servers are visible. With a single server, labels are hidden (it's implicit).
- **Server selector on new chat**: When multiple servers are connected, the new conversation input shows a dropdown to pick which server to create the conversation on.
- **Quick switching**: The header shows a server dropdown for managing connections (connect/disconnect servers, add new ones).
- **Settings panel**: Full CRUD for server configurations under Settings > Servers.

### Architecture

```
ServerRegistry (stores/servers.ts)
  └─ ServerConfig[] persisted to localStorage
       ├─ Local  (pre-configured, default)
       └─ custom servers added by user (including cloud instances from auth flow)

ApiContext (contexts/ApiContext.tsx)
  └─ manages active ApiClient for the primary server
       └─ handles connection, auto-reconnect, auth

useMultiServerConversations (hooks/)
  └─ fetches conversation lists from all connected servers in parallel
       └─ tags each ConversationSummary with serverId
            └─ merged + sorted in the unified sidebar

ConversationList
  └─ renders server label per conversation (when multi-server)
```

### Data model

```typescript
interface ServerConfig {
  id: string;
  name: string;          // "Local", "Cloud", "bob-vm", etc.
  baseUrl: string;
  authToken: string | null;
  useAuthToken: boolean;
  isPreset?: boolean;    // pre-configured servers can't be deleted
}

// ConversationSummary gets a serverId field
interface ConversationSummary {
  id: string;
  serverId?: string;     // which server this conversation is from
  serverName?: string;   // display name for the label
  // ... existing fields
}
```

## Host analytics events

The web UI has no analytics and sends nothing anywhere. A page that embeds it in
its own window (such as gptme.ai) can listen for `gptme:analytics` events on
`window` and forward the ones it wants:

```ts
window.addEventListener('gptme:analytics', (e) => {
  const { event, properties } = (e as CustomEvent).detail;
});
```

| Event                        | Properties                                                                                                                                                                 |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tool_confirmation_resolved` | `conversation_id`, `tool`, `decision` (`accept_once` \| `accept_turn` \| `accept_session` \| `skip` \| `edit`), `approval_source` (`prompt` \| `turn` \| `session_policy`) |
| `user_message_sent`          | `conversation_id`, `has_files`, `new_conversation`, `source` (`composer` \| `queue` \| `seed` \| `retry`)                                                                  |

Properties never contain message content, tool arguments or file contents. See
`src/lib/hostAnalytics.ts` for the exact semantics.

## Tech stack

- Vite
- TypeScript
- React
- shadcn-ui / Tailwind CSS
- [Legend State](https://legendapp.com/open-source/state/) for reactive state
- [TanStack Query](https://tanstack.com/query) for server data fetching

## Development

```sh
npm run dev             # development server
npm run build           # production build (includes type checking)
npm run lint            # linting + type checking
npm run typecheck       # type checking only
npm run typecheck:watch # type checking in watch mode
```

### Developer staging deploy trigger

The Developer settings panel can trigger a GitHub Actions staging deployment through
the connected gptme server when the trigger is explicitly configured:

```sh
GPTME_WEBUI_ENABLE_DEV_DEPLOY=true \
GPTME_WEBUI_GITHUB_TOKEN=github_pat_with_actions_workflow_scope \
GPTME_WEBUI_DEPLOY_REPOSITORY=gptme/gptme \
GPTME_WEBUI_DEPLOY_WORKFLOW=webui-staging.yml \
GPTME_WEBUI_DEPLOY_REF=master \
gptme-server --cors-origin='http://localhost:5701'
```

Optional `GPTME_WEBUI_DEPLOY_INPUTS_JSON='{"environment":"staging"}'` adds
workflow inputs for staging workflows that declare them.

## Testing

```sh
npm test                # all tests
npm run test:watch      # watch mode
npm run test:coverage   # with coverage
npm run test:e2e        # Playwright end-to-end tests
```

[gptme]: https://github.com/gptme/gptme
