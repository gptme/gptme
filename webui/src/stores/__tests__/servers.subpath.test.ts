import { expect, it, jest } from '@jest/globals';
import { serverRegistry$ } from '../servers';

// Importing the store with empty localStorage is a fresh install; the mount point
// is read at import time, hence a separate file from servers.test.ts.
jest.mock('@/utils/viteEnv', () => ({
  isViteDev: false,
  isEmbeddedMode: false,
  viteBase: '/chat/',
}));

it('seeds a fresh install with the mounted server, before any discovery', () => {
  expect(serverRegistry$.peek().servers).toEqual([
    expect.objectContaining({ name: 'Local', isPreset: true, baseUrl: 'http://localhost/chat' }),
  ]);
});
