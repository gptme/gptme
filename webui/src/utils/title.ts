import { invokeTauri, isTauriEnvironment } from '@/utils/tauri';

export const APP_TITLE = 'gptme';

/**
 * What the window title exposes about the viewed session.
 * - 'app': only "gptme" (no session information at all)
 * - 'title': the human session title (default; matches the historical browser title)
 * - 'id': a stable session marker, without the human title
 * - 'title-id': the session marker followed by the human title
 */
export type WindowTitleMode = 'app' | 'title' | 'id' | 'title-id';

export const WINDOW_TITLE_MODES: readonly WindowTitleMode[] = ['app', 'title', 'id', 'title-id'];

/**
 * The session the window is attributed to. Identity is the *source* session:
 * the harness that produced it plus its full session ID, never a shortened ID
 * and never the ID of a viewer wrapping another harness's transcript.
 */
export interface WindowSessionDescriptor {
  /** Source harness, e.g. "gptme", "claude-code", "codex". */
  harness: string;
  /** Full source session ID (for gptme: the conversation ID). */
  sessionId: string;
  /** Opaque local server registry ID, scoping IDs across connected servers. */
  serverId?: string;
  /** Human-readable title; only shown in 'title' and 'title-id' modes. */
  title?: string;
}

/** Version prefix of the session marker; bump on any incompatible change. */
export const SESSION_MARKER_VERSION = 'gptme-session:v1';

// Percent-encode everything outside a conservative safe set, so a value can
// never contain a space, '=', '[', ']' or a control character. That keeps the
// marker unambiguous to parse: split on spaces, then on the first '='.
function encodeMarkerValue(value: string): string {
  return encodeURIComponent(value).replace(
    /[!'()*~]/g,
    (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`
  );
}

/**
 * Format the versioned session marker:
 *
 *   [gptme-session:v1 harness=<h> id=<full-id>( server=<server-id>)?]
 *
 * Values are percent-encoded (RFC 3986 unreserved characters stay literal).
 * Field order is fixed; consumers should still parse by key. A consumer joins
 * focused window events to sessions by (server, harness, id).
 */
export function formatSessionMarker(session: WindowSessionDescriptor): string {
  const fields = [
    `harness=${encodeMarkerValue(session.harness)}`,
    `id=${encodeMarkerValue(session.sessionId)}`,
  ];
  if (session.serverId) {
    fields.push(`server=${encodeMarkerValue(session.serverId)}`);
  }
  return `[${SESSION_MARKER_VERSION} ${fields.join(' ')}]`;
}

/** Parse a marker produced by {@link formatSessionMarker}; null if absent or unknown version. */
export function parseSessionMarker(windowTitle: string): WindowSessionDescriptor | null {
  const match = windowTitle.match(/\[gptme-session:v1((?: [a-z]+=[^\s[\]=]*)+)\]/);
  if (!match) return null;
  const fields: Record<string, string> = {};
  for (const part of match[1].trim().split(' ')) {
    const eq = part.indexOf('=');
    fields[part.slice(0, eq)] = decodeURIComponent(part.slice(eq + 1));
  }
  if (!fields.harness || !fields.id) return null;
  return {
    harness: fields.harness,
    sessionId: fields.id,
    ...(fields.server ? { serverId: fields.server } : {}),
  };
}

// Window titles are single-line: collapse control characters and whitespace runs.
function sanitizeTitle(title: string): string {
  // eslint-disable-next-line no-control-regex
  return title.replace(/[\u0000-\u001f\u007f-\u009f\s]+/g, ' ').trim();
}

/**
 * Build the window title for the current view.
 *
 * `session` is the viewed session (null on Tasks, Agents and other non-session
 * views, and while navigation is unresolved). `fallbackTitle` is a non-session
 * label such as a task name; it never carries a marker and is only shown in
 * modes that allow human-readable titles ('title' and 'title-id').
 */
export function formatWindowTitle(
  mode: WindowTitleMode,
  session: WindowSessionDescriptor | null,
  fallbackTitle?: string
): string {
  if (mode === 'app') return APP_TITLE;
  if (!session) {
    // 'id' promises no human-readable text, so non-session labels are dropped too.
    if (mode === 'id') return APP_TITLE;
    const fallback = fallbackTitle ? sanitizeTitle(fallbackTitle) : '';
    return fallback ? `${APP_TITLE} - ${fallback}` : APP_TITLE;
  }
  const title = session.title ? sanitizeTitle(session.title) : '';
  if (mode === 'title') {
    return title ? `${APP_TITLE} - ${title}` : APP_TITLE;
  }
  const marker = formatSessionMarker(session);
  // The marker precedes the human title so truncation by the OS or a watcher
  // never cuts the join key off.
  if (mode === 'title-id' && title) {
    return `${APP_TITLE} ${marker} ${title}`;
  }
  return `${APP_TITLE} ${marker}`;
}

// Native title updates are serialized and coalesced: only one IPC call is in
// flight, and when it settles only the most recent requested title is sent.
// This prevents a slow earlier call from overwriting a later navigation.
let pendingNativeTitle: string | null = null;
let nativeTitleInFlight = false;
let lastNativeTitle: string | null = null;
let nativeTitleWarned = false;

function currentWindowLabel(): string {
  const metadata = window.__TAURI_INTERNALS__?.metadata as
    { currentWindow?: { label?: unknown } } | undefined;
  const label = metadata?.currentWindow?.label;
  return typeof label === 'string' && label ? label : 'main';
}

async function flushNativeTitle(): Promise<void> {
  if (nativeTitleInFlight) return;
  nativeTitleInFlight = true;
  try {
    while (pendingNativeTitle !== null) {
      const title = pendingNativeTitle;
      pendingNativeTitle = null;
      if (title === lastNativeTitle) continue;
      try {
        await invokeTauri('plugin:window|set_title', {
          label: currentWindowLabel(),
          value: title,
        });
        lastNativeTitle = title;
      } catch (error) {
        // Never let a native failure break navigation; document.title is still set.
        if (!nativeTitleWarned) {
          nativeTitleWarned = true;
          console.warn('Failed to set native window title:', error);
        }
      }
    }
  } finally {
    nativeTitleInFlight = false;
  }
}

/** Set the document title and, inside the desktop app, the native window title. */
export function applyWindowTitle(title: string): Promise<void> {
  document.title = title;
  if (!isTauriEnvironment()) return Promise.resolve();
  pendingNativeTitle = title;
  return flushNativeTitle();
}

/** Test-only: reset the native title queue between tests. */
export function resetNativeTitleStateForTests(): void {
  pendingNativeTitle = null;
  nativeTitleInFlight = false;
  lastNativeTitle = null;
  nativeTitleWarned = false;
}
