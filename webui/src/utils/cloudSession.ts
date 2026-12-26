import { markCloudSignInStarted } from '@/utils/cloudSignIn';
import { getCloudAppBaseUrl, isCloudApiBaseUrl } from '@/utils/connectionConfig';
import { invokeTauri, isTauriEnvironment } from '@/utils/tauri';

export const CLOUD_SIGN_IN_ENDED = 'Your gptme.ai sign-in has ended.';

/**
 * When a gptme.ai token runs out, in unix seconds; null if it doesn't say.
 * The user token is a JWT (`exp`), the event stream token `payload.signature` (`e`).
 */
function tokenExpiry(token: string | null | undefined): number | null {
  const parts = token?.split('.') ?? [];
  if (parts.length !== 2 && parts.length !== 3) return null;
  try {
    const payload = parts[parts.length - 2].replace(/-/g, '+').replace(/_/g, '/');
    const { exp, e } = JSON.parse(atob(payload)) as { exp?: unknown; e?: unknown };
    const expiry = parts.length === 3 ? exp : e;
    return typeof expiry === 'number' ? expiry : null;
  } catch {
    return null;
  }
}

/**
 * Whether a request to gptme.ai that just failed did so because the sign-in ran
 * out. Only in the app: on gptme.ai the site around the chat renews the tokens.
 * Ask after a failure only, because the clock of this computer may be wrong.
 */
export function cloudSignInExpired(client: {
  baseUrl: string;
  authHeader: string | null;
  sseToken: string | null;
}): boolean {
  if (!isTauriEnvironment() || !isCloudApiBaseUrl(client.baseUrl)) return false;
  const now = Date.now() / 1000;
  return [client.authHeader?.replace(/^Bearer /, ''), client.sseToken].some((token) => {
    const expiry = tokenExpiry(token);
    return expiry !== null && expiry <= now;
  });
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
