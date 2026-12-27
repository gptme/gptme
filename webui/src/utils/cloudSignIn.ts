/**
 * Remembers that the user started a cloud sign-in from this app, so the auth
 * code that comes back can be told apart from one that arrived in a link.
 *
 * localStorage, because the desktop and mobile callbacks reload the webview and
 * the OS may restart the app while the browser is in front.
 */
const STORAGE_KEY = 'gptme-cloud-sign-in-started';
const MAX_AGE_MS = 10 * 60 * 1000;

export function markCloudSignInStarted(): void {
  try {
    localStorage.setItem(STORAGE_KEY, String(Date.now()));
  } catch {
    // Storage unavailable: the callback asks for confirmation instead.
  }
}

/** The user backed out, so a code that arrives later was not asked for. */
export function clearCloudSignInStarted(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Storage unavailable: nothing was recorded.
  }
}

/** Whether a sign-in was started recently. Clears the record: one code each. */
export function takeCloudSignInStarted(): boolean {
  try {
    const startedAt = Number(localStorage.getItem(STORAGE_KEY));
    localStorage.removeItem(STORAGE_KEY);
    const age = Date.now() - startedAt;
    return startedAt > 0 && age >= 0 && age < MAX_AGE_MS;
  } catch {
    return false;
  }
}
