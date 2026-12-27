import { conversations$, hasLiveLogWrites, setConnected } from '@/stores/conversations';
import type { ApiClient } from '@/utils/api';

/**
 * Which chats of this tab keep a live event stream.
 *
 * A browser opens at most six HTTP/1.1 connections to one server, shared by all
 * its tabs, and every stream holds one. A chat on screen keeps its stream. One in
 * the background keeps it too, so that it can chime and notify, also when a job it
 * started wakes it later. Only when the tabs together hold too many streams do idle
 * chats give theirs up: those in the background, then the ones a hidden tab shows.
 * Reopening the chat or the tab catches up on what was missed.
 */

/** Upper limit for one tab. */
const MAX_CONNECTED = 3;
/** Upper limit for all tabs per server, which leaves two connections for loading and sending. */
const MAX_SHARED = 4;
const CHECK_MS = 1000;
/** A turn looks idle for a moment between two steps, so one idle check is not enough. */
const IDLE_CHECKS = 3;

type StreamClient = Pick<ApiClient, 'baseUrl' | 'closeEventStream' | 'pauseEventStream'>;

interface Chat {
  client: StreamClient;
  /** Panes showing it: the split view can show one chat twice. 0 = in the background. */
  panes: number;
  idleChecks: number;
  /** Gave up its stream because the tab is hidden; resumes when it is shown. */
  paused: boolean;
}

/** Chats that may hold a stream. Those in the background are ordered oldest first. */
const chats = new Map<string, Chat>();
/** One held lock per stream: how tabs count each other's, also after a crash. */
const slots = new Map<string, () => void>();
let timer: ReturnType<typeof setTimeout> | undefined;

/** Browsers limit connections per host, so streams to different servers don't add up. */
function lockName(client: StreamClient): string {
  return `gptme-event-stream ${new URL(client.baseUrl, window.location.href).host}`;
}

function holdSlot(id: string, client: StreamClient) {
  if (slots.has(id)) return;
  const held = new Promise<void>((resolve) => slots.set(id, resolve));
  navigator.locks?.request(lockName(client), { mode: 'shared' }, () => held).catch(() => {});
}

/** Tells to which servers the tabs hold too many streams: all, if the browser can't say (plain http). */
async function findCrowded(): Promise<(client: StreamClient) => boolean> {
  try {
    const { held = [] } = await navigator.locks.query();
    return (client) => held.filter(({ name }) => name === lockName(client)).length > MAX_SHARED;
  } catch {
    return () => true;
  }
}

function isBusy(id: string): boolean {
  const state = conversations$.get(id)?.peek();
  if (!state) return false;
  return (
    hasLiveLogWrites(id) ||
    state.generationPrompt !== undefined ||
    // A dropped connection clears the fields below while the server works on
    state.disconnectedGenerationPrompt !== undefined ||
    state.connectionStatus === 'connecting' ||
    state.connectionStatus === 'reconnecting' ||
    state.needsInitialStep ||
    state.pendingTool !== null ||
    state.pendingElicitation !== null ||
    !!state.announcedTools?.length ||
    !!state.pendingSteers?.length
  );
}

function freeSlot(id: string) {
  slots.get(id)?.();
  slots.delete(id);
}

function closeStream(id: string) {
  chats.get(id)?.client.closeEventStream(id);
  chats.delete(id);
  freeSlot(id);
  if (conversations$.get(id)?.peek()) setConnected(id, false);
}

function pauseStream(id: string, chat: Chat) {
  chat.paused = true;
  chat.client.pauseEventStream(id);
  freeSlot(id);
}

/** Chats nobody is looking at that still hold a stream, those in the background first. */
function unseenChats(): [string, Chat][] {
  const all = [...chats];
  return [
    ...all.filter(([, chat]) => chat.panes === 0),
    ...(document.hidden ? all.filter(([, chat]) => chat.panes > 0 && !chat.paused) : []),
  ];
}

async function checkStreams() {
  for (const [id, chat] of unseenChats()) {
    chat.idleChecks = isBusy(id) ? 0 : chat.idleChecks + 1;
  }
  const idleChats = () => unseenChats().filter(([, chat]) => chat.idleChecks >= IDLE_CHECKS);
  if (idleChats().length > 0) {
    const crowded = await findCrowded();
    // One at a time: other tabs are making room as well. Looked up again, since
    // a chat may have come back on screen meanwhile.
    const [id, chat] = idleChats().find(([, { client }]) => crowded(client)) ?? [];
    if (id && chat && !isBusy(id)) {
      if (chat.panes === 0) closeStream(id);
      else pauseStream(id, chat);
    }
  }
  timer = undefined;
  scheduleCheck();
}

function scheduleCheck() {
  if (unseenChats().length > 0) timer ??= setTimeout(() => void checkStreams(), CHECK_MS);
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    for (const [id, chat] of chats) {
      // The client reopens a paused stream itself when the page is shown.
      if (chat.paused) holdSlot(id, chat.client);
      chat.paused = false;
      chat.idleChecks = 0;
    }
  }
  scheduleCheck();
});

/** Mark a chat as shown by one pane. Returns the function that takes the mark away. */
export function showOnScreen(id: string, client: StreamClient): () => void {
  const chat = chats.get(id) ?? { client, panes: 0, idleChecks: 0, paused: false };
  if (chat.client !== client) {
    // Replaced, e.g. by a new token: it opens a stream of its own, also in a hidden tab.
    freeSlot(id);
    chat.client = client;
    chat.paused = false;
  }
  chat.panes += 1;
  chat.idleChecks = 0;
  chats.set(id, chat);
  if (!chat.paused) holdSlot(id, client);
  scheduleCheck();
  let released = false;
  return () => {
    // Twice (e.g. React StrictMode unmounting again) must not count another pane away.
    if (released) return;
    released = true;
    chat.panes -= 1;
    if (chat.panes > 0) return;
    chat.idleChecks = 0;
    // Back in as the newest
    chats.delete(id);
    chats.set(id, chat);
    scheduleCheck();
  };
}

/** Before chat `opening` opens its stream: close the oldest background ones over the limit. */
export function makeRoomForStream(opening: string) {
  const isConnected = (id: string) => !!conversations$.get(id)?.peek()?.isConnected;
  // It may still count as connected, when a new client replaces its stream.
  const others = [...conversations$.peek().keys()].filter((id) => id !== opening);
  const connected = others.filter(isConnected).length;
  const excess = connected - MAX_CONNECTED + 1;
  if (excess <= 0) return;
  const background = [...chats].filter(([id, chat]) => chat.panes === 0 && isConnected(id));
  background.slice(0, excess).forEach(([id]) => closeStream(id));
}
