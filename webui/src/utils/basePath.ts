import { viteBase } from '@/utils/viteEnv';

/**
 * Mount point of the web UI (Vite `base`), for serving under a sub-path such
 * as `https://host.example/chat/` behind a prefix-stripping reverse proxy.
 *
 * Build with `VITE_BASE_PATH=/chat/` to mount there. The default build is
 * mounted at `/`. A relative base (`./`, used by the extension build) has no
 * server-side mount point, so it counts as the root.
 */

/** Normalize a Vite base to '' (root) or '/prefix' (no trailing slash). */
export function mountPath(base: string = viteBase ?? '/'): string {
  if (!base.startsWith('/')) return '';
  return base.replace(/\/+$/, '');
}

/** Absolute path of a same-origin resource under the mount point. */
export function mountUrl(path: string, base?: string): string {
  return `${mountPath(base)}/${path.replace(/^\/+/, '')}`;
}
