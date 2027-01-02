import { markCloudSignInStarted } from '@/utils/cloudSignIn';
import { serverRegistry$, updateServer } from '@/stores/servers';
import { getCloudAppBaseUrl, isCloudApiBaseUrl } from '@/utils/connectionConfig';
import { invokeTauri, isTauriEnvironment } from '@/utils/tauri';

export const CLOUD_SIGN_IN_ENDED = 'Your gptme.ai sign-in has ended.';

interface CloudClient {
  baseUrl: string;
  authHeader: string | null;
}

/** A time in unix seconds from a base64url JSON part of a token; null if it doesn't say. */
function readExpiry(part: string, field: 'exp' | 'e'): number | null {
  try {
    const payload = JSON.parse(atob(part.replace(/-/g, '+').replace(/_/g, '/')));
    return typeof payload[field] === 'number' ? payload[field] : null;
  } catch {
    return null;
  }
}

/** When a JWT runs out, in unix seconds; null if it doesn't say. */
function tokenExpiry(token: string | undefined): number | null {
  const parts = token?.split('.') ?? [];
  return parts.length === 3 ? readExpiry(parts[1], 'exp') : null;
}

function isCloudInApp(client: CloudClient): boolean {
  return isTauriEnvironment() && isCloudApiBaseUrl(client.baseUrl);
}

/**
 * Whether the app is signed in with a pass of its own. It lasts for weeks, can be
 * revoked in the gptme.ai settings, and doesn't say itself when it ends.
 */
export function hasAppPass(client: CloudClient): boolean {
  return !!client.authHeader?.startsWith('Bearer gptme_pat_') && isCloudInApp(client);
}

/**
 * Whether the gptme.ai sign-in is past its end by the clock of this computer.
 * That clock may be wrong, so it only counts once the server has refused a
 * request (401/403). Only in the app: on gptme.ai the site around the chat
 * renews the tokens.
 */
export function cloudSignInExpired(client: CloudClient): boolean {
  if (!isCloudInApp(client)) return false;
  const expiry = tokenExpiry(client.authHeader?.replace(/^Bearer /, ''));
  return expiry !== null && expiry <= Date.now() / 1000;
}

/**
 * Whether this refusal means that only a new sign-in helps. `body` is the answer's JSON, if any.
 *
 * gptme.ai refuses an expired token with a 403 too, as an HTML page from its gateway. A 403 in
 * JSON comes from the server behind the gateway: the token was accepted, the action was not.
 */
export function isSignInEnded(client: CloudClient, response: Response, body: unknown): boolean {
  const { status } = response;
  if (status !== 401 && status !== 403) return false;
  if (status === 403 && response.headers?.get('Content-Type')?.includes('json')) return false;
  if (cloudSignInExpired(client)) return true;
  if (status !== 401 || !hasAppPass(client)) return false;
  // Production's gateway answers a refused pass with its own HTML page, so the code never arrives.
  const type = response.headers?.get('Content-Type');
  if (type && !type.includes('json')) return true;
  const code = (body as { error?: unknown } | null)?.error;
  return code === 'token_revoked' || code === 'token_expired' || code === 'invalid_token';
}

/**
 * Where the app gets a new token for its live updates, which lasts two hours; null
 * if it has none to get. The answer also tells whether the pass was revoked.
 */
export function streamTokenUrl(client: CloudClient): string | null {
  if (!hasAppPass(client)) return null;
  const { origin, pathname } = new URL(client.baseUrl);
  const instance = /^\/api\/v1\/instances\/([^/]+)\/?$/.exec(pathname)?.[1];
  return instance ? `${origin}/api/v1/operator/instances/${instance}` : null;
}

/** Whether a token for live updates is missing or (nearly) past its end. */
export function streamTokenRunsOut(token: string | null): boolean {
  const expiry = token ? readExpiry(token.split('.')[0], 'e') : null;
  return expiry === null || expiry - 60 <= Date.now() / 1000;
}

/**
 * Keep a renewed token for the next start of the app. The client must have it
 * already: the pool replaces a client whose token differs from the stored one,
 * and that would interrupt the open chats.
 */
export function storeStreamToken(client: CloudClient & { sseToken: string | null }): void {
  for (const server of serverRegistry$.get().servers) {
    if (server.baseUrl === client.baseUrl && `Bearer ${server.authToken}` === client.authHeader) {
      updateServer(server.id, { sseToken: client.sseToken });
    }
  }
}

/**
 * Open the gptme.ai sign-in in the system browser. The code comes back by deep
 * link. Rejects with a message that names the address if no browser opens.
 */
export async function openCloudSignIn(): Promise<void> {
  const url = `${getCloudAppBaseUrl()}/authorize`;
  markCloudSignInStarted();
  try {
    await invokeTauri('plugin:opener|open_url', { url });
  } catch {
    throw new Error(`Could not open the browser. Open ${url} to sign in.`);
  }
}
