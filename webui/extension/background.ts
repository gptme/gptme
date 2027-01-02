// background.ts — service worker: GptmeClient + message bus

import {
  parseExtensionStreamLine,
  type ParsedExtensionStreamEvent,
} from '../src/utils/extensionStreamEvents';

const DEFAULT_SERVER_URL = 'http://localhost:5700';

interface StorageSync {
  serverUrl?: string;
  apiKey?: string;
}

interface StorageLocal {
  apiKey?: string;
}

interface StorageSession {
  lastSelection?: string;
  lastSelectionUrl?: string;
  lastSelectionTitle?: string;
  lastConversationId?: string;
}

interface ExtensionMessage {
  role: 'user' | 'assistant' | 'system' | 'tool';
  content: string;
  hide?: boolean;
}

interface ConversationSummary {
  id: string;
  name: string;
  modified: number;
  messages: number;
  last_message_preview?: string;
}

interface ConversationResponse {
  id: string;
  name: string;
  log: ExtensionMessage[];
  logfile: string;
}

type Connected = Extract<ParsedExtensionStreamEvent, { type: 'connected' }>;

class GptmeClient {
  constructor(
    private readonly baseUrl: string,
    private readonly apiKey?: string
  ) {}

  private headers(): Record<string, string> {
    const h: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.apiKey) h['Authorization'] = `Bearer ${this.apiKey}`;
    return h;
  }

  async ping(): Promise<boolean> {
    try {
      const resp = await fetch(`${this.baseUrl}/api/v2/server/health`, {
        headers: this.headers(),
        signal: AbortSignal.timeout(3000),
      });
      return resp.ok;
    } catch {
      return false;
    }
  }

  async createConversation(id: string, systemMsg?: string): Promise<void> {
    const body: Record<string, unknown> = {};
    if (systemMsg) body.config = { chat: { system_prompt: systemMsg } };
    const resp = await fetch(`${this.baseUrl}/api/v2/conversations/${id}`, {
      method: 'PUT',
      headers: this.headers(),
      body: JSON.stringify(body),
    });
    if (!resp.ok) throw new Error(`createConversation failed: ${resp.status}`);
  }

  async getConversations(limit = 20): Promise<ConversationSummary[]> {
    const resp = await fetch(`${this.baseUrl}/api/v2/conversations?limit=${limit}`, {
      headers: this.headers(),
    });
    if (!resp.ok) throw new Error(`getConversations failed: ${resp.status}`);
    return (await resp.json()) as ConversationSummary[];
  }

  async getConversation(id: string): Promise<ConversationResponse> {
    const resp = await fetch(`${this.baseUrl}/api/v2/conversations/${encodeURIComponent(id)}`, {
      headers: this.headers(),
    });
    if (!resp.ok) throw new Error(`getConversation failed: ${resp.status}`);
    return (await resp.json()) as ConversationResponse;
  }

  async postMessage(convId: string, content: string, role = 'user'): Promise<void> {
    const resp = await fetch(`${this.baseUrl}/api/v2/conversations/${convId}`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ role, content }),
    });
    if (!resp.ok) throw new Error(`postMessage failed: ${resp.status}`);
  }

  async step(convId: string, sessionId: string): Promise<void> {
    const resp = await fetch(`${this.baseUrl}/api/v2/conversations/${convId}/step`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ session_id: sessionId }),
    });
    if (!resp.ok) throw new Error(`step failed: ${resp.status}`);
  }

  /** Returns true if the call had already been decided, e.g. from another client. */
  async confirmTool(convId: string, toolId: string, action: 'confirm' | 'skip'): Promise<boolean> {
    const resp = await fetch(`${this.baseUrl}/api/v2/conversations/${convId}/tool/confirm`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({ tool_id: toolId, action }),
    });
    if (!resp.ok) throw new Error(`tool ${action} failed: ${resp.status}`);
    const body = (await resp.json()) as { message?: string };
    return body.message === 'Tool already handled';
  }

  // Uses fetch instead of EventSource so the Authorization header can be sent
  // (EventSource does not support custom headers, which would force the API key
  // into the URL query string where it appears in server logs).
  // The stream stays open across steps: a turn that uses tools ends one step,
  // waits for approval, then generates again. `connected` resolves with the
  // session id that /step requires and any calls already waiting.
  subscribeEvents(
    convId: string,
    onEvent: (event: ParsedExtensionStreamEvent) => void,
    onLost: (msg: string) => void,
    // Runs before any later event is handled, so a snapshot built from
    // `connected` cannot land after the events that followed it.
    onConnected?: (event: Connected) => void
  ): { connected: Promise<Connected>; cancel: () => void } {
    const controller = new AbortController();
    const cancel = () => controller.abort();
    let isConnected = false;

    const connected = new Promise<Connected>((resolve, reject) => {
      const read = async () => {
        const resp = await fetch(`${this.baseUrl}/api/v2/conversations/${convId}/events`, {
          headers: { ...this.headers(), Accept: 'text/event-stream' },
          signal: controller.signal,
        });
        if (!resp.ok || !resp.body) throw new Error(`SSE request failed: ${resp.status}`);
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) throw new Error('SSE connection lost');
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() ?? '';

          for (const line of lines) {
            const event = parseExtensionStreamLine(line);
            if (!event || controller.signal.aborted) continue;
            if (event.type === 'connected') {
              isConnected = true;
              onConnected?.(event);
              resolve(event);
            } else {
              onEvent(event);
            }
          }
        }
      };

      read().catch((err: Error) => {
        const reason = err.message.startsWith('SSE') ? err.message : 'SSE connection lost';
        if (!isConnected) reject(new Error(reason));
        else if (!controller.signal.aborted) onLost(reason);
      });
    });

    return { connected, cancel };
  }
}

async function getSettings(): Promise<{ serverUrl: string; apiKey?: string }> {
  const [syncData, localData] = await Promise.all([
    chrome.storage.sync.get(['serverUrl', 'apiKey']) as Promise<StorageSync>,
    chrome.storage.local.get(['apiKey']) as Promise<StorageLocal>,
  ]);

  let apiKey = localData.apiKey;
  if (!apiKey && syncData.apiKey) {
    apiKey = syncData.apiKey;
    await chrome.storage.local.set({ apiKey });
  }
  if (syncData.apiKey) {
    await chrome.storage.sync.remove('apiKey');
  }

  return {
    serverUrl: syncData.serverUrl ?? DEFAULT_SERVER_URL,
    apiKey,
  };
}

async function getClient(): Promise<GptmeClient> {
  const data = await getSettings();
  return new GptmeClient(data.serverUrl, data.apiKey);
}

interface ActiveStream {
  cancel: () => void;
  port: chrome.runtime.Port;
}

// Active SSE subscriptions keyed by conversationId
const activeStreams = new Map<string, ActiveStream>();

/**
 * Stop the active stream for `convId`.
 *
 * When `displacedBy` is passed and the current owner is a *different* port, the
 * owner is told it lost the stream before being cancelled. Without that notice
 * the displaced panel never sees `DONE` or `ERROR` (the abort is swallowed by
 * `read().catch`) and hangs with the spinner and the composer held. The notice
 * also acts as the takeover guard: a panel that receives it shows the error and
 * stops rather than re-attaching, so two busy panels cannot ping-pong.
 */
function stopActiveStream(convId: string, displacedBy?: chrome.runtime.Port) {
  const existing = activeStreams.get(convId);
  if (!existing) return;
  if (displacedBy && existing.port !== displacedBy) {
    postToPort(existing.port, {
      type: 'ERROR',
      convId,
      error: 'Another panel took over this conversation stream',
      terminal: true,
    });
  }
  existing.cancel();
  activeStreams.delete(convId);
}

function toPortMessage(event: ParsedExtensionStreamEvent): Record<string, unknown> {
  switch (event.type) {
    case 'token':
      return { type: 'TOKEN', token: event.token };
    case 'started':
      return { type: 'GENERATING' };
    case 'retry':
      // Empties the half reply the panel shows, as a new reply does.
      return { type: 'GENERATING' };
    case 'complete':
      return { type: 'REPLY', content: event.content };
    case 'tool_pending':
      return { type: 'TOOL_PENDING', tool: event.tool };
    case 'tool_running':
      return { type: 'TOOL_RUNNING', toolId: event.toolId };
    case 'tool_complete':
      return { type: 'TOOL_COMPLETE', toolId: event.toolId };
    case 'tool_state':
      return {
        type: 'TOOL_STATE',
        pendingTools: event.pendingTools,
        runningTools: event.executingTools,
        generating: event.generating,
      };
    case 'tool_output':
      return { type: 'TOOL_OUTPUT', output: event.output };
    case 'step_complete':
      return { type: 'STEP_COMPLETE' };
    case 'error':
      return { type: 'ERROR', error: event.error };
    default:
      // Server pings become port traffic, which keeps the worker alive while a
      // tool waits for approval.
      return { type: 'KEEPALIVE' };
  }
}

function postToPort(port: chrome.runtime.Port, msg: Record<string, unknown>): boolean {
  try {
    port.postMessage(msg);
    return true;
  } catch {
    return false;
  }
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== 'gptme-stream') return;

  let convId: string | null = null;
  let closed = false;

  port.onDisconnect.addListener(() => {
    closed = true;
    if (convId && activeStreams.get(convId)?.port === port) {
      stopActiveStream(convId);
    }
  });

  port.onMessage.addListener((msg: Record<string, unknown>) => {
    if (msg.type === 'CANCEL') {
      if (convId && activeStreams.get(convId)?.port === port) stopActiveStream(convId);
      return;
    }

    // ATTACH restores approvals left waiting when a conversation is reopened.
    const attach = msg.type === 'ATTACH';
    if (msg.type !== 'SEND_AND_STEP' && !attach) {
      postToPort(port, { type: 'ERROR', error: `Unknown type: ${String(msg.type)}` });
      return;
    }

    void (async () => {
      const currentConvId = String(msg.convId ?? '');
      convId = currentConvId;
      const content = typeof msg.content === 'string' ? msg.content : '';
      if (!currentConvId || (!content && !attach)) {
        postToPort(port, {
          type: 'ERROR',
          convId: currentConvId,
          error: 'Missing conversation id or content',
        });
        return;
      }

      try {
        const cl = await getClient();
        // A send may already have taken over this conversation while we waited, and
        // its stream is not ours to cancel.
        if (attach && closed) return;
        if (!attach) {
          await cl.postMessage(currentConvId, content);
          await chrome.storage.session.set({
            lastConversationId: currentConvId,
          } satisfies StorageSession);
          // The server has the question. The selection it carried is used up, also
          // when the panel that sent it is gone before the stream starts.
          const sent = typeof msg.selection === 'string' ? msg.selection : '';
          if (sent) {
            const saved = (await chrome.storage.session.get('lastSelection')) as StorageSession;
            if (saved.lastSelection === sent) {
              await chrome.storage.session.set({ lastSelection: '' } satisfies StorageSession);
              // The selection is global: other open panels must not offer it again (unless
              // they already hold a newer one, hence `used`).
              chrome.runtime
                .sendMessage({ type: 'SELECTION_UPDATE', selection: '', used: sent })
                .catch(() => {});
            }
          }
          postToPort(port, { type: 'ACCEPTED', convId: currentConvId });
        }

        // A passive ATTACH must not displace a live owner: another panel may be
        // mid-generation or waiting on a tool approval. Only a send takes over.
        const owner = activeStreams.get(currentConvId);
        if (attach && owner && owner.port !== port) {
          postToPort(port, {
            type: 'ERROR',
            convId: currentConvId,
            terminal: true,
            error: 'Another panel already owns this conversation stream',
          });
          return;
        }

        // Cancel any existing stream (telling a different owner it was displaced),
        // then subscribe BEFORE step so early tokens aren't missed.
        stopActiveStream(currentConvId, port);

        let stepComplete = false;
        let generating = !attach;
        let pendingTools = new Set<string>();
        let executingTools = new Set<string>();
        const stopIfIdle = () => {
          if (
            stepComplete &&
            !generating &&
            pendingTools.size === 0 &&
            executingTools.size === 0 &&
            activeStreams.get(currentConvId)?.port === port
          ) {
            stopActiveStream(currentConvId);
          }
        };
        const stream = cl.subscribeEvents(
          currentConvId,
          (event) => {
            // A completed step can still be waiting on tools. Release ownership
            // only once the turn is idle, including tool-state updates after it.
            if (event.type === 'started') {
              generating = true;
              stepComplete = false;
              // The server starts a reply only once no call awaits a decision.
              // A skipped call gets no other event, so drop it here.
              pendingTools.clear();
            } else if (event.type === 'step_complete') {
              generating = false;
              stepComplete = true;
            } else if (event.type === 'tool_pending') {
              pendingTools.add(event.tool.toolId);
            } else if (event.type === 'tool_running') {
              pendingTools.delete(event.toolId);
              executingTools.add(event.toolId);
            } else if (event.type === 'tool_complete') {
              executingTools.delete(event.toolId);
            } else if (event.type === 'tool_state') {
              generating = event.generating;
              pendingTools = new Set(event.pendingTools.map((tool) => tool.toolId));
              executingTools = new Set(event.executingTools);
            }
            if (!postToPort(port, { ...toPortMessage(event), convId: currentConvId })) {
              stopActiveStream(currentConvId);
            } else if (event.type === 'error') {
              stopActiveStream(currentConvId);
            } else if (event.type === 'step_complete' || event.type === 'tool_state') {
              stopIfIdle();
            }
          },
          (error) => {
            if (activeStreams.get(currentConvId)?.port === port)
              activeStreams.delete(currentConvId);
            postToPort(port, { type: 'ERROR', convId: currentConvId, error });
          },
          (connectedEvent) => {
            pendingTools = new Set(connectedEvent.pendingTools.map((tool) => tool.toolId));
            executingTools = new Set(connectedEvent.executingTools);
            if (!attach) return;
            generating = connectedEvent.generating;
            // A restored generation still owes its completion events; an idle
            // tool snapshot must not cut off the reply before step_complete.
            stepComplete = !generating;
            const working = generating || executingTools.size > 0;
            // One snapshot so a re-attach can drop stale cards if the server is idle,
            // and keep the stream when a generation or tool is still running.
            postToPort(port, {
              type: 'SNAPSHOT',
              convId: currentConvId,
              pendingTools: connectedEvent.pendingTools,
              runningTools: connectedEvent.executingTools,
              generating,
            });
            if (!(working || pendingTools.size > 0)) {
              if (activeStreams.get(currentConvId)?.port === port) stopActiveStream(currentConvId);
            }
          }
        );
        activeStreams.set(currentConvId, { cancel: stream.cancel, port });

        const { sessionId } = await stream.connected;
        if (attach) return;
        await cl.step(currentConvId, sessionId);
        postToPort(port, { type: 'STARTED', convId: currentConvId });
      } catch (e) {
        // A newer send may already own this conversation's stream.
        if (activeStreams.get(currentConvId)?.port === port) stopActiveStream(currentConvId);
        postToPort(port, {
          type: 'ERROR',
          convId: currentConvId,
          error: e instanceof Error ? e.message : String(e),
        });
      }
    })();
  });
});

chrome.runtime.onMessage.addListener(
  (
    msg: Record<string, unknown>,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (r: unknown) => void
  ) => {
    (async () => {
      if (msg.type === 'PING') {
        const cl = await getClient();
        const ok = await cl.ping();
        sendResponse({ ok });
        return;
      }

      if (msg.type === 'CREATE_CONV') {
        try {
          const convId = String(msg.convId ?? '');
          if (!convId) throw new Error('Missing conversation id');
          const cl = await getClient();
          await cl.createConversation(convId, msg.systemMsg as string | undefined);
          await chrome.storage.session.set({ lastConversationId: convId } satisfies StorageSession);
          sendResponse({ ok: true });
        } catch (e) {
          sendResponse({ ok: false, error: e instanceof Error ? e.message : String(e) });
        }
        return;
      }

      if (msg.type === 'LIST_CONVS') {
        try {
          const limit = typeof msg.limit === 'number' ? msg.limit : 20;
          const cl = await getClient();
          const conversations = await cl.getConversations(limit);
          sendResponse({ ok: true, conversations });
        } catch (e) {
          sendResponse({ ok: false, error: e instanceof Error ? e.message : String(e) });
        }
        return;
      }

      if (msg.type === 'LOAD_CONV') {
        try {
          const convId = String(msg.convId ?? '');
          if (!convId) throw new Error('Missing conversation id');
          const cl = await getClient();
          const conversation = await cl.getConversation(convId);
          await chrome.storage.session.set({ lastConversationId: convId } satisfies StorageSession);
          sendResponse({ ok: true, conversation });
        } catch (e) {
          sendResponse({ ok: false, error: e instanceof Error ? e.message : String(e) });
        }
        return;
      }

      if (msg.type === 'CONFIRM_TOOL') {
        try {
          const convId = String(msg.convId ?? '');
          const toolId = String(msg.toolId ?? '');
          if (!convId || !toolId) throw new Error('Missing conversation or tool id');
          if (msg.action !== 'confirm' && msg.action !== 'skip') {
            throw new Error(`Unknown tool action: ${String(msg.action)}`);
          }
          const cl = await getClient();
          const alreadyHandled = await cl.confirmTool(convId, toolId, msg.action);
          sendResponse({ ok: true, alreadyHandled });
        } catch (e) {
          sendResponse({ ok: false, error: e instanceof Error ? e.message : String(e) });
        }
        return;
      }

      if (msg.type === 'CANCEL') {
        const convId = msg.convId as string;
        stopActiveStream(convId);
        sendResponse({ ok: true });
        return;
      }

      if (msg.type === 'SELECTION') {
        // Store selection for panel retrieval on open
        await chrome.storage.session.set({
          lastSelection: msg.selection as string | undefined,
          lastSelectionUrl: msg.url as string | undefined,
          lastSelectionTitle: msg.title as string | undefined,
        } satisfies StorageSession);
        // Broadcast to open panels
        chrome.runtime
          .sendMessage({
            type: 'SELECTION_UPDATE',
            selection: msg.selection,
            url: msg.url,
            title: msg.title,
          })
          .catch(() => {});
        sendResponse({ ok: true });
        return;
      }

      if (msg.type === 'GET_SELECTION') {
        const data = (await chrome.storage.session.get([
          'lastSelection',
          'lastSelectionUrl',
          'lastSelectionTitle',
          'lastConversationId',
        ])) as StorageSession;
        sendResponse(data);
        return;
      }

      // Unknown message type — reply immediately so the channel closes
      sendResponse({ ok: false, error: `Unknown type: ${String(msg.type)}` });
    })();
    return true; // keep channel open for async sendResponse
  }
);

// Open side panel on action click
chrome.action.onClicked.addListener(async (tab) => {
  if (tab.id) {
    await chrome.sidePanel.open({ tabId: tab.id });
  }
});
