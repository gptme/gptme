import { PRESET_LOCAL } from '@/types/servers';
import { isEmbeddedMode } from '@/utils/viteEnv';

/** Whether this is the auto-created Local preset, still at its default URL.
 *  Normalizes both `localhost` and `127.0.0.1` to treat them as equivalent. */
export function isDefaultPreset(server: { isPreset?: boolean; baseUrl: string }): boolean {
  if (server.isPreset !== true) return false;
  const normalize = (url: string) =>
    url
      .toLowerCase()
      .replace(/\/+$/, '')
      .replace(/\blocalhost\b/g, '127.0.0.1');
  return normalize(server.baseUrl) === normalize(PRESET_LOCAL.baseUrl);
}

/**
 * Whether a server is a Local entry the user never asked for: the default preset
 * in an embedded/hosted build (gptme.ai), without a token of its own. Such an
 * entry is not listed and not contacted unless the user adds it explicitly.
 */
export function isImplicitLocalServer(
  server: { isPreset?: boolean; baseUrl: string; authToken?: string | null },
  isEmbedded: boolean = isEmbeddedMode
): boolean {
  return isEmbedded && isDefaultPreset(server) && !server.authToken;
}

/** Whether a server is the default local preset, not a custom local port. */
export function isDefaultLocalServerUrl(baseUrl: string): boolean {
  return ['http://127.0.0.1:5700', 'http://localhost:5700'].includes(baseUrl.replace(/\/+$/, ''));
}

/** Whether a URL is the desktop app's own server, which runs on `port`. */
export function isAppServerUrl(baseUrl: string, port: number): boolean {
  return [`http://127.0.0.1:${port}`, `http://localhost:${port}`].includes(
    baseUrl.replace(/\/+$/, '')
  );
}
