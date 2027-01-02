import { test, expect, type Page } from '@playwright/test';
import { existsSync, readFileSync, statSync } from 'fs';
import { createServer } from 'http';
import type { AddressInfo } from 'net';
import path from 'path';
import { buildApp } from './build-app';

// The UI mounted at /chat/ (a VITE_BASE_PATH production build) behind an
// emulated prefix-stripping proxy: everything outside /chat/ on the origin
// belongs to something else.
const token = 'sub-path-test-token';
let dist: string;

// Build here rather than in a webServer, so only runs that select these tests
// pay for it and they never pick up a stale bundle. One worker, one build.
test.describe.configure({ mode: 'default' });
test.beforeAll(() => {
  test.setTimeout(180_000);
  const { config, workerIndex } = test.info();
  const webui = path.dirname(config.configFile!);
  dist = path.join(webui, 'node_modules/.cache', `dist-subpath-${workerIndex}`);
  buildApp(webui, dist, {
    VITE_BASE_PATH: '/chat/',
    VITE_HOME_URL: '/',
    VITE_HOME_LABEL: 'Dashboard',
  });
});

test.use({ storageState: { cookies: [], origins: [] } });

test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

async function serveUnderSubPath(page: Page, origin: string, { failProbes = 0 } = {}) {
  const outsideMount: string[] = [];
  let probes = 0;
  await page.route('http://127.0.0.1:5700/**', (route) => route.abort());
  await page.route(`${origin}/**`, async (route) => {
    const { pathname } = new URL(route.request().url());
    if (!pathname.startsWith('/chat/')) {
      outsideMount.push(pathname);
      await route.fulfill({ status: 404, body: 'not the chat UI' });
    } else if (pathname === '/chat/api/v2') {
      if (probes++ < failProbes) await route.abort();
      else await route.fulfill({ json: { api_version: 2, message: 'gptme v2 API' } });
    } else if (pathname.startsWith('/chat/api/')) {
      await route.fulfill({
        json: pathname === '/chat/api/v2/conversations' ? { conversations: [], total: 0 } : {},
      });
    } else {
      const file = path.join(dist, pathname.slice('/chat/'.length));
      const isAsset = existsSync(file) && statSync(file).isFile();
      await route.fulfill({ path: isAsset ? file : path.join(dist, 'index.html') });
    }
  });
  return outsideMount;
}

const savedServers = (page: Page) =>
  page.evaluate(() => JSON.parse(localStorage.getItem('gptme_servers') ?? '{}').servers);

test('@dev-only sub-path mount finds its server and survives a deep-link reload', async ({
  page,
}) => {
  const origin = 'http://sub-path.gptme.test:5700';
  const outsideMount = await serveUnderSubPath(page, origin);
  const connected = () =>
    page.waitForResponse(
      (response) =>
        response.url().startsWith(`${origin}/chat/api/v2/conversations`) && response.ok()
    );

  let response = connected();
  await page.goto(`${origin}/chat/history#userToken=${token}`);
  await response;
  await expect
    .poll(() => savedServers(page))
    .toEqual([expect.objectContaining({ baseUrl: `${origin}/chat`, authToken: token })]);

  response = connected();
  await page.reload();
  await response;
  await expect(page).toHaveURL(`${origin}/chat/history`);
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(page.getByRole('img', { name: 'gptme logo' })).toHaveJSProperty('complete', true);
  expect(outsideMount).toEqual([]);
});

test('@dev-only sub-path fresh install keeps the mount point when discovery fails', async ({
  page,
}) => {
  // Loopback pages seed their Local preset before discovery succeeds.
  const origin = 'http://localhost:5799';
  await serveUnderSubPath(page, origin, { failProbes: 1 });

  await page.goto(`${origin}/chat/`);

  await expect
    .poll(() => savedServers(page))
    .toEqual([expect.objectContaining({ baseUrl: `${origin}/chat` })]);
});

test('@dev-only the page can be installed from under the mount, behind a login', async ({
  page,
  context,
}) => {
  // A real server, because intercepted requests don't show which ones carry the login.
  const server = createServer((request, response) => {
    if (!request.headers.cookie?.includes('login=yes')) {
      response.writeHead(401).end();
      return;
    }
    const { pathname } = new URL(request.url!, 'http://localhost');
    const file = path.join(dist, pathname.slice('/chat/'.length));
    const isAsset = existsSync(file) && statSync(file).isFile();
    response.end(readFileSync(isAsset ? file : path.join(dist, 'index.html')));
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    const origin = `http://localhost:${(server.address() as AddressInfo).port}`;
    await context.addCookies([{ name: 'login', value: 'yes', url: origin }]);
    await page.goto(`${origin}/chat/`);

    const cdp = await context.newCDPSession(page);
    const { url, errors, manifest, data } = await cdp.send('Page.getAppManifest');
    expect(errors).toEqual([]);
    // A refused manifest is no error to Chromium: it reports defaults without this data.
    expect(JSON.parse(data ?? 'null')).toMatchObject({ name: 'gptme', display: 'standalone' });
    expect(url).toBe(`${origin}/chat/manifest.webmanifest`);
    expect(manifest).toMatchObject({ startUrl: `${origin}/chat/`, scope: `${origin}/chat/` });
  } finally {
    server.closeAllConnections();
    server.close();
  }
});

test('@dev-only a phone finds the way back to the surrounding site', async ({ page }) => {
  const origin = 'http://localhost:5799';
  const outsideMount = await serveUnderSubPath(page, origin);
  await page.setViewportSize({ width: 412, height: 839 });
  await page.goto(`${origin}/chat/history`);

  await page.getByRole('button', { name: 'More' }).click();
  await page.getByRole('link', { name: 'Dashboard' }).click();
  await expect(page).toHaveURL(`${origin}/`);
  expect(outsideMount).toContain('/');
});
