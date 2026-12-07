/** Whether a server is the default local preset, not a custom local port. */
export function isDefaultLocalServerUrl(baseUrl: string): boolean {
  return ['http://127.0.0.1:5700', 'http://localhost:5700'].includes(baseUrl.replace(/\/+$/, ''));
}
