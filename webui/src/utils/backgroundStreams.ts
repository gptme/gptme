import { conversations$, hasLiveLogWrites, setConnected } from '@/stores/conversations';
import type { ApiClient } from '@/utils/api';

/**
 * Which chats of this tab keep a live event stream.
 *
 * A browser opens at most six HTTP/1.1 connections to one server, shared by all
 * its tabs, and every stream holds one. A chat on screen keeps its stream. One in
 * the background keeps it only while its turn runs or waits for an answer, so that
 * it can still chime and notify. Reopening a chat catches up on what it missed.
 */

/** Upper limit for a tab whose background chats are all busy. */
const MAX_CONNECTED = 3;
const CHECK_MS = 1000;
/** A turn looks idle for a moment between two steps, so one idle check is not enough. */
const IDLE_CHECKS = 3;

type StreamClient = Pick<ApiClient, 'closeEventStream'>;

/** Panes showing a chat: the split view can show one twice. */
const panes = new Map<string, number>();
/** Chats that left the screen, oldest first. */
const background = new Map<string, { client: StreamClient; idleChecks: number }>();
let timer: ReturnType<typeof setTimeout> | undefined;

function isBusy(id: string): boolean {
  const state = conversations$.get(id)?.peek();
  if (!state) return false;
  return (
    hasLiveLogWrites(id) ||
    state.generationPrompt !== undefined ||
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
  if (conversations$.get(id)?.peek()) setConnected(id, false);
}

function checkBackground() {
  timer = undefined;
  for (const [id, entry] of [...background]) {
    entry.idleChecks = isBusy(id) ? 0 : entry.idleChecks + 1;
    if (entry.idleChecks >= IDLE_CHECKS) closeStream(id);
  }
  scheduleCheck();
}

function scheduleCheck() {
  if (background.size > 0) timer ??= setTimeout(checkBackground, CHECK_MS);
}

/** Mark a chat as shown by one pane. Returns the function that takes the mark away. */
export function showOnScreen(id: string, client: StreamClient): () => void {
  panes.set(id, (panes.get(id) ?? 0) + 1);
  background.delete(id);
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
