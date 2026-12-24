# gptme-acp

ACP (Agent Client Protocol) entry point for [gptme](https://github.com/gptme/gptme).

Configure an ACP client such as a terminal UI, editor, or script to launch
`uvx gptme-acp`. The client sends prompts and receives streamed replies
and tool updates over standard input and output.

## Usage

### Quick start (no install required)

```bash
uvx gptme-acp
```

### Persistent install

```bash
pipx install gptme-acp
gptme-acp
```

## What this package does

The package installs `gptme[acp]` and exposes `gptme-acp` as its default
executable. The agent communicates with the client using JSON-RPC over stdio.

## ACP Agent Registry

This package exists so gptme can be listed in the [ACP agent registry](https://github.com/agentclientprotocol/registry):

```json
{
  "package": "gptme-acp",
  "launch": {"type": "uvx"}
}
```

Clients that support the registry can discover the agent there. Without this package, the registry cannot launch gptme because:

- `uvx gptme` runs the interactive CLI, not the ACP server
- `uvx --from 'gptme[acp]' gptme-acp` requires `--from`, a shape the registry cannot express
- Extras-qualified specs like `gptme[acp]` fail the registry's package-existence check

## Configuration

The ACP agent uses gptme's standard configuration (`~/.config/gptme/config.toml`). If you use environment variables for API keys, make sure your client passes them to the agent.

## Documentation

Full ACP documentation: https://gptme.org/docs/acp.html
