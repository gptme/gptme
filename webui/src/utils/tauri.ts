// Detect if we're running in Tauri environment.
//
// Tauri v2 only exposes `window.__TAURI__` when `app.withGlobalTauri` is enabled
// in tauri.conf.json (default: false). However, `window.__TAURI_INTERNALS__` is
// always injected by the Tauri runtime, so check it too — otherwise the webui
// silently takes the non-Tauri/manual onboarding path inside the packaged desktop
// app. See gptme/gptme#2226.
export const isTauriEnvironment = () => {
  if (typeof window === 'undefined') return false;
  return window.__TAURI__ !== undefined || window.__TAURI_INTERNALS__ !== undefined;
};

// Detect macOS desktop Tauri, where the native titlebar uses Overlay style and
// the top bar must reserve left inset for traffic lights and expose a drag region.
export const isTauriMacOS = () => {
  if (!isTauriEnvironment() || typeof navigator === 'undefined') return false;
  // iPadOS 13+ WKWebView defaults to desktop mode ("MacIntel" / "Macintosh")
  // with multi-touch support; exclude touch devices so iPad doesn't get a
  // 76px traffic-light gutter.
  if (typeof navigator.maxTouchPoints === 'number' && navigator.maxTouchPoints > 1) {
    return false;
  }
  const uaDataPlatform = (navigator as Navigator & { userAgentData?: { platform?: string } })
    .userAgentData?.platform;
  const platform = uaDataPlatform || navigator.platform || navigator.userAgent || '';
  return /mac/i.test(platform) && !/iphone|ipad|ipod/i.test(platform);
};

export const isTauriAndroid = () =>
  isTauriEnvironment() && typeof navigator !== 'undefined' && /android/i.test(navigator.userAgent);

// Invoke a Tauri IPC command. Tauri v2 exposes `invoke` on `window.__TAURI__.core`
// when `withGlobalTauri` is true, and on `window.__TAURI_INTERNALS__` regardless.
// Keeping this as a thin wrapper avoids adding `@tauri-apps/api` as a webui
// dependency just to call a handful of commands from the desktop shell.
export async function invokeTauri<T = unknown>(
  command: string,
  args?: Record<string, unknown>
): Promise<T> {
  if (typeof window === 'undefined') {
    throw new Error('Tauri API is not available in this environment');
  }
  const globalCore = (window.__TAURI__ as { core?: { invoke?: unknown } } | undefined)?.core;
  const invoke = globalCore?.invoke ?? window.__TAURI_INTERNALS__?.invoke;
  if (typeof invoke !== 'function') {
    throw new Error('Tauri invoke API is not available');
  }
  return (invoke as (cmd: string, args?: Record<string, unknown>) => Promise<T>)(command, args);
}

// Listen to a Tauri event emitted from Rust via `window.__TAURI__.event.listen`.
// Returns an unlisten function (no-op outside Tauri).
export async function listenTauri<T = unknown>(
  event: string,
  handler: (payload: T) => void
): Promise<() => void> {
  if (typeof window === 'undefined') return () => {};
  const globalEvent = (
    window.__TAURI__ as
      | {
          event?: { listen?: (e: string, cb: (ev: { payload: T }) => void) => Promise<() => void> };
        }
      | undefined
  )?.event;
  if (typeof globalEvent?.listen !== 'function') {
    return () => {};
  }
  return globalEvent.listen(event, (ev) => handler(ev.payload));
}
