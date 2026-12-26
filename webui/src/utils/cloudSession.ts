import { markCloudSignInStarted } from '@/utils/cloudSignIn';
import { getCloudAppBaseUrl, isCloudApiBaseUrl } from '@/utils/connectionConfig';
import { invokeTauri, isTauriEnvironment } from '@/utils/tauri';

export const CLOUD_SIGN_IN_ENDED = 'Your gptme.ai sign-in has ended.';

/** When a JWT runs out, in unix seconds; null if it doesn't say. */
function tokenExpiry(token: string | undefined): number | null {
  const parts = token?.split('.') ?? [];
  if (parts.length !== 3) return null;
  try {
    const payload = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const { exp } = JSON.parse(atob(payload)) as { exp?: unknown };
    return typeof exp === 'number' ? exp : null;
  } catch {
    return null;
  }
}

/**
 * Whether the gptme.ai sign-in is past its end by the clock of this computer.
 * That clock may be wrong, so it only counts once the server has refused a
 * request (401/403). Only in the app: on gptme.ai the site around the chat
 * renews the tokens.
 */
export function cloudSignInExpired(client: {
  baseUrl: string;
  authHeader: string | null;
}): boolean {
  if (!isTauriEnvironment() || !isCloudApiBaseUrl(client.baseUrl)) return false;
  const expiry = tokenExpiry(client.authHeader?.replace(/^Bearer /, ''));
  return expiry !== null && expiry <= Date.now() / 1000;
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
