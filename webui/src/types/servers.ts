export interface ServerConfig {
  id: string;
  name: string;
  baseUrl: string;
  authToken: string | null;
  useAuthToken: boolean;
  /** Short-lived instance-scoped SSE token (gptme-cloud#1076). Used for EventSource ?token= instead of the Supabase JWT. */
  sseToken?: string | null;
  /** The account a gptme.ai app pass (`gptme_pat_…`) was made for, as the server named it at sign-in.
   *  Bound to that pass: it counts only while `authToken` is still `token`. */
  passAccount?: { token: string; id: string } | null;
  createdAt: number;
  lastUsedAt: number;
  isPreset?: boolean; // pre-configured servers can't be deleted
  isPageServer?: boolean; // discovered serving the web UI on its own origin
  /** The desktop app pointed this entry at its own bundled server, on whatever port it got
   *  that launch. Cleared when the URL is edited by hand. */
  sidecarManaged?: boolean;
}

export interface ServerRegistry {
  servers: ServerConfig[];
  activeServerId: string; // primary server for new conversations
  connectedServerIds: string[]; // all currently connected servers
}

export const PRESET_LOCAL: Omit<ServerConfig, 'id' | 'createdAt' | 'lastUsedAt'> = {
  name: 'Local',
  baseUrl: 'http://127.0.0.1:5700',
  authToken: null,
  useAuthToken: false,
  isPreset: true,
};

// Keep for backwards compat
export const DEFAULT_SERVER_CONFIG = PRESET_LOCAL;

export function generateServerId(): string {
  return `server_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}

/**
 * The id for a server added by URL. Conversation links carry it (`?server=<id>`),
 * so the same URL must get the same id again after the entry was removed and
 * re-added, and in another browser. 53-bit string hash (cyrb53), not a secret.
 */
export function serverIdForUrl(normalizedUrl: string): string {
  let h1 = 0xdeadbeef;
  let h2 = 0x41c6ce57;
  for (let i = 0; i < normalizedUrl.length; i++) {
    const ch = normalizedUrl.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return `server_${(4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36)}`;
}
