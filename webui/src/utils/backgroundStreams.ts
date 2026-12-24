import { conversations$, hasLiveLogWrites, setConnected } from '@/stores/conversations';
import type { ApiClient } from '@/utils/api';

/**
 * Which chats of this tab keep a live event stream.
 *
 * A browser opens at most six HTTP/1.1 connections to one server, shared by all
 * its tabs, and every stream holds one. A chat on screen keeps its stream. One in
 * the background keeps it too, so that it can chime and notify, also when a job it
 * started wakes it later. Only when the tabs together hold too many streams do idle
 * background chats give theirs up. Reopening a chat catches up on what it missed.
 */

/** Upper limit for one tab. */
const MAX_CONNECTED = 3;
/** Upper limit for all tabs, which leaves two connections for loading and sending. */
const MAX_SHARED = 4;
const CHECK_MS = 1000;
/** A turn looks idle for a moment between two steps, so one idle check is not enough. */
const IDLE_CHECKS = 3;
const LOCK_NAME = 'gptme-event-stream';

type StreamClient = Pick<ApiClient, 'closeEventStream'>;

/** Panes showing a chat: the split view can show one twice. */
const panes = new Map<string, number>();
/** Chats that left the screen, oldest first. */
const background = new Map<string, { client: StreamClient; idleChecks: number }>();
/** One held lock per stream: how tabs count each other's, also after a crash. */
const slots = new Map<string, () => void>();
let timer: ReturnType<typeof setTimeout> | undefined;

function holdSlot(id: string) {
  if (slots.has(id)) return;
  const held = new Promise<void>((resolve) => slots.set(id, resolve));
  navigator.locks?.request(LOCK_NAME, { mode: 'shared' }, () => held).catch(() => {});
}

/** Whether the tabs hold too many streams. Assumed so where the browser can't tell (plain http). */
async function isCrowded(): Promise<boolean> {
  try {
    const { held = [] } = await navigator.locks.query();
    return held.filter((lock) => lock.name === LOCK_NAME).length > MAX_SHARED;
  } catch {
    return true;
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

function closeStream(id: string) {
  background.get(id)?.client.closeEventStream(id);
  background.delete(id);
  slots.get(id)?.();
  slots.delete(id);
  if (conversations$.get(id)?.peek()) setConnected(id, false);
}

async function checkBackground() {
  for (const [id, entry] of background) {
    entry.idleChecks = isBusy(id) ? 0 : entry.idleChecks + 1;
  }
  const oldestIdle = () =>
    [...background].find(([, entry]) => entry.idleChecks >= IDLE_CHECKS)?.[0];
  if (oldestIdle() !== undefined && (await isCrowded())) {
    // One at a time: other tabs are making room as well. Looked up again, since
    // the chat may have come back on screen meanwhile.
    const id = oldestIdle();
    if (id !== undefined && !isBusy(id)) closeStream(id);
  }
  timer = undefined;
  scheduleCheck();
}

function scheduleCheck() {
  if (background.size > 0) timer ??= setTimeout(() => void checkBackground(), CHECK_MS);
}

/** Mark a chat as shown by one pane. Returns the function that takes the mark away. */
export function showOnScreen(id: string, client: StreamClient): () => void {
  panes.set(id, (panes.get(id) ?? 0) + 1);
  background.delete(id);
  holdSlot(id);
  return () => {
    const left = (panes.get(id) ?? 1) - 1;
    if (left > 0) {
      panes.set(id, left);
      return;
    }
    panes.delete(id);
    background.set(id, { client, idleChecks: 0 });
    scheduleCheck();
  };
}

/** Before a chat opens its stream: close the oldest background ones over the limit. */
export function makeRoomForStream() {
  const connected = [...conversations$.peek().values()].filter((c) => c.isConnected).length;
  const excess = connected - MAX_CONNECTED + 1;
  if (excess > 0) [...background.keys()].slice(0, excess).forEach(closeStream);
}
