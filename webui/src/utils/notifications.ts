/**
 * System notification utilities for desktop notifications.
 *
 * When running inside Tauri, the browser Notification API may be unreliable in
 * the embedded WebView (it can no-op silently depending on platform and OS
 * permission state).  We therefore prefer the native Tauri notification plugin
 * (`tauri-plugin-notification`) whenever `window.__TAURI_INTERNALS__` is
 * present, falling back to the standard browser API for plain-web usage.
 */

import { isTauriEnvironment, invokeTauri } from './tauri';
import { mountUrl } from './basePath';

type NotificationPermission = 'default' | 'granted' | 'denied';

let notificationPermission: NotificationPermission = 'default';

// ---------------------------------------------------------------------------
// Tauri-native notification helpers (no extra npm package — uses invokeTauri)
// ---------------------------------------------------------------------------

async function tauriIsPermissionGranted(): Promise<boolean> {
  try {
    return await invokeTauri<boolean>('plugin:notification|is_permission_granted');
  } catch {
    return false;
  }
}

async function tauriRequestPermission(): Promise<NotificationPermission> {
  try {
    return await invokeTauri<NotificationPermission>('plugin:notification|request_permission');
  } catch {
    return 'denied';
  }
}

/**
 * Show a notification via the Tauri native plugin.
 * Returns true if the notification was sent, false on any error/denial.
 */
async function showTauriNotification(
  title: string,
  body?: string,
  options?: { icon?: string; tag?: string }
): Promise<boolean> {
  try {
    const granted = await tauriIsPermissionGranted();
    if (!granted) {
      const perm = await tauriRequestPermission();
      if (perm !== 'granted') {
        console.warn('Tauri notification permission denied');
        return false;
      }
    }
    // tauri-plugin-notification v2 Options supports `icon`; it has no `tag`
    // field, so browser-API tag dedup has no native equivalent — calls relying
    // on tag dedup may stack instead of replace on desktop.
    //
    // The payload key must be `options`: the Rust command is
    // `notify(_app, notification: State<..>, options: NotificationData)`, so
    // Tauri deserializes the command arguments from an `options` field (the
    // `notification` param is injected app state, not payload). The plugin's own
    // injected shim confirms it — `init-iife.js` calls
    // `invoke("plugin:notification|notify", { options: ... })`. Passing
    // `notification` fails deserialization, which the catch below turns into a
    // silent fallback, i.e. the native path never sends.
    await invokeTauri('plugin:notification|notify', {
      options: {
        title,
        body,
        ...(options?.icon ? { icon: options.icon } : {}),
      },
    });
    // Deliberately do not touch `notificationPermission`: it tracks the
    // *browser* Notification permission, a separate domain from the native
    // grant. Recording the native grant there would let a later native failure
    // fall through to `new Notification()` without the browser permission
    // request ever running.
    console.log('Tauri native notification shown:', title);
    return true;
  } catch (error) {
    console.error('Tauri native notification failed, will fall back:', error);
    return false;
  }
}

// ---------------------------------------------------------------------------
// Browser Notification API helpers
// ---------------------------------------------------------------------------

/**
 * Request notification permission from the browser
 */
export async function requestNotificationPermission(): Promise<NotificationPermission> {
  if (!('Notification' in window)) {
    console.warn('This browser does not support notifications');
    return 'denied';
  }

  if (Notification.permission !== 'default') {
    notificationPermission = Notification.permission as NotificationPermission;
    return notificationPermission;
  }

  try {
    const permission = await Notification.requestPermission();
    notificationPermission = permission as NotificationPermission;
    console.log('Notification permission:', permission);
    return permission as NotificationPermission;
  } catch (error) {
    console.error('Failed to request notification permission:', error);
    notificationPermission = 'denied';
    return 'denied';
  }
}

/**
 * Check if notifications are supported and permitted
 */
export function isNotificationSupported(): boolean {
  return 'Notification' in window && notificationPermission === 'granted';
}

/**
 * Check if the current tab is active/visible
 */
export function isTabActive(): boolean {
  // WebKit can leave document.hidden=false after a Tauri window is minimized
  // or withdrawn. Focus reflects whether the user can actually see/interact
  // with the window, which is what the notification gate cares about.
  return !document.hidden && document.hasFocus();
}

/**
 * Show a system notification.
 *
 * In Tauri: attempts the native plugin first; falls back to browser API on
 * failure so the web-only path is unchanged.
 * In browser: uses the standard Notification API directly.
 */
export async function showNotification(
  title: string,
  options?: {
    body?: string;
    icon?: string;
    tag?: string;
    requireInactive?: boolean;
  }
): Promise<Notification | null> {
  // Only show when window is not in focus (when requireInactive is set)
  if (options?.requireInactive && isTabActive()) {
    console.info('Tab is active, skipping notification', {
      documentHidden: document.hidden,
      documentHasFocus: document.hasFocus(),
    });
    return null;
  }

  // Try Tauri native notifications first — avoids WebView permission quirks
  if (isTauriEnvironment()) {
    const sent = await showTauriNotification(title, options?.body, options);
    if (sent) return null; // Native notification sent; no browser Notification object
    // Fall through to browser API on failure
  }

  // Browser Notification API path
  if (!('Notification' in window)) {
    console.warn('Notifications not supported in this browser');
    return null;
  }

  if (notificationPermission === 'default') {
    await requestNotificationPermission();
  }

  if (notificationPermission !== 'granted') {
    console.warn('Notification permission denied');
    return null;
  }

  try {
    const notification = new Notification(title, {
      body: options?.body,
      icon: options?.icon || mountUrl('/favicon.png'),
      tag: options?.tag,
      badge: mountUrl('/favicon.png'),
      silent: false,
    });

    setTimeout(() => {
      notification.close();
    }, 5000);

    notification.onclick = () => {
      window.focus();
      notification.close();
    };

    console.log('Browser notification shown:', title);
    return notification;
  } catch (error) {
    console.error('Failed to show notification:', error);
    return null;
  }
}

/**
 * Show notification when agent completes generation
 */
export async function notifyGenerationComplete(conversationName?: string): Promise<void> {
  const title = 'gptme - Response Complete';
  const body = conversationName
    ? `Agent finished responding in "${conversationName}"`
    : 'Agent finished responding';

  await showNotification(title, {
    body,
    tag: 'generation-complete',
    requireInactive: true,
  });
}

/**
 * Show notification when tool confirmation is needed
 */
export async function notifyToolConfirmation(
  toolName?: string,
  conversationName?: string
): Promise<void> {
  const title = 'gptme - Confirmation Required';
  const body = toolName
    ? `Tool "${toolName}" needs confirmation${conversationName ? ` in "${conversationName}"` : ''}`
    : `Tool confirmation required${conversationName ? ` in "${conversationName}"` : ''}`;

  await showNotification(title, {
    body,
    tag: 'tool-confirmation',
    requireInactive: true,
  });
}

/**
 * Get the current notification permission status
 */
export function getNotificationPermission(): NotificationPermission {
  return notificationPermission;
}
