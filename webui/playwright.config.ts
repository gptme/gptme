/* eslint-env node */

import { defineConfig, devices } from '@playwright/test';

const port = process.env.PORT || 5701;
// Production build mounted at /chat/, for e2e/sub-path.spec.ts.
const subPathPort = process.env.SUBPATH_PORT || 5702;
const subPathDist = 'node_modules/.cache/dist-subpath';
const parsedWorkers = Number.parseInt(process.env.PLAYWRIGHT_WORKERS ?? '', 10);
// 2 workers on 4-vCPU CI runners cuts the 113-test suite ~2x while leaving
// full CPU headroom for Vite, gptme-server, and rAF frame-timing specs
// (3 workers caused 1px peakScrollHeight jitter in turn-stability.spec.ts).
const ciWorkers = Number.isFinite(parsedWorkers) && parsedWorkers > 0 ? parsedWorkers : 2;

export default defineConfig({
  testDir: './e2e',
  testIgnore: ['**/helpers/**'],
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? ciWorkers : undefined,
  reporter: 'html',
  use: {
    baseURL: 'http://127.0.0.1:' + port,
    trace: 'on-first-retry',
    // Failing frame/geometry oracles (turn-stability.spec.ts) report chunk, phase and
    // text; the screenshot is the nearest visual evidence of the final page state.
    screenshot: 'only-on-failure',
    // Skip the first-run setup wizard in all E2E tests by default.
    // Tests that need to verify the wizard itself must override storageState
    // at the test level (e.g. `test.use({ storageState: { cookies: [], origins: [] } })`).
    storageState: {
      cookies: [],
      origins: [
        {
          origin: 'http://127.0.0.1:' + port,
          localStorage: [
            {
              name: 'gptme-settings',
              value: JSON.stringify({ hasCompletedSetup: true }),
            },
          ],
        },
      ],
    },
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
  webServer: [
    {
      command: `npm run dev -- --host 127.0.0.1 --port ${port}`,
      url: 'http://127.0.0.1:' + port,
      reuseExistingServer: !process.env.CI,
    },
    {
      command:
        `npx vite build --outDir ${subPathDist} --emptyOutDir && ` +
        `npx vite preview --outDir ${subPathDist} --host 127.0.0.1 --port ${subPathPort} --strictPort`,
      env: { VITE_BASE_PATH: '/chat/' },
      url: `http://127.0.0.1:${subPathPort}/chat/`,
      reuseExistingServer: !process.env.CI,
      timeout: 180_000,
    },
  ],
});
