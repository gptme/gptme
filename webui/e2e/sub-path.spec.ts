import { test, expect, type Page } from '@playwright/test';

// The UI mounted at /chat/ (VITE_BASE_PATH build, served by the second
// webServer in playwright.config.ts) behind an emulated prefix-stripping proxy:
// everything outside /chat/ on the origin belongs to something else.
const frontend = `http://127.0.0.1:${process.env.SUBPATH_PORT || 5702}`;
const token = 'sub-path-test-token';

test.use({ storageState: { cookies: [], origins: [] } });

test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

async function serveUnderSubPath(page: Page, origin: string, { failProbes = 0 } = {}) {
  const outsideMount: string[] = [];
  let probes = 0;
  await page.route('http://127.0.0.1:5700/**', (route) => route.abort());
  await page.route(`${origin}/**`, async (route) => {
    const { pathname, search } = new URL(route.request().url());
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
      const response = await route.fetch({ url: `${frontend}${pathname}${search}` });
      await route.fulfill({ response });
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
