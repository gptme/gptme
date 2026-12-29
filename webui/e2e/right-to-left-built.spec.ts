import { test, expect, type Locator, type Page } from '@playwright/test';
import { execFileSync } from 'child_process';
import { existsSync, statSync } from 'fs';
import path from 'path';

// right-to-left-text.spec.ts runs against the dev server, which does not
// minify CSS. The build did, and turned the :dir(rtl) rules into :lang(...)
// rules that never matched on the <html lang="en"> page (#7666). So this file
// runs the built app.

test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

const origin = 'http://built.gptme.test:5700';
const id = 'right-to-left';
const title = 'محادثة طويلة جدا عن الحليب والخبز والقهوة والشاي والسكر في المطبخ';
const reply = [
  'افتح الملف ثم شغل الأمر.',
  '| الاسم | العدد |\n|---|---|\n| حليب | 2 |',
  'Das ist ein deutscher Satz.',
].join('\n\n');

async function serveBuiltApp(page: Page, dist: string) {
  await page.route('http://127.0.0.1:5700/**', (route) => route.abort());
  await page.route(`${origin}/**`, async (route) => {
    const { pathname } = new URL(route.request().url());
    const json = (body: unknown) => route.fulfill({ json: body });
    if (pathname === '/api/v2') return json({ api_version: 2, message: 'gptme v2 API' });
    if (pathname.endsWith('/events')) {
      const connected = {
        type: 'connected',
        session_id: 'rtl-session',
        generating: false,
        executing_tools: [],
        pending_tools: [],
      };
      return route.fulfill({
        headers: { 'Content-Type': 'text/event-stream' },
        body: `data: ${JSON.stringify(connected)}\n\n`,
      });
    }
    if (pathname === '/api/v2/conversations')
      return json({
        conversations: [
          { id, name: title, message_count: 1, modified: 1796688000 },
          {
            id: 'left-to-right',
            name: 'A long conversation about milk, bread, coffee, tea and sugar in the kitchen',
            message_count: 1,
            modified: 1796687000,
          },
        ],
        total: 2,
      });
    if (pathname === `/api/v2/conversations/${id}`)
      return json({
        id,
        name: title,
        log: [{ role: 'assistant', content: reply, timestamp: '2026-12-29T10:00:00Z' }],
        branches: {},
        workspace: '.',
      });
    if (pathname.endsWith('/models'))
      return json({
        default: 'mock/echo',
        recommended: [],
        models: [{ id: 'mock/echo', provider: 'mock', model: 'echo' }],
      });
    if (pathname.endsWith('/user/settings')) return json({ providers_configured: ['mock'] });
    if (pathname.endsWith('/user')) return json({ username: 'rtl-test' });
    if (pathname.endsWith('/config')) return json({ model: 'mock/echo', stream: true });
    if (pathname.startsWith('/api/')) return json({});
    const file = path.join(dist, pathname);
    const isAsset = existsSync(file) && statSync(file).isFile();
    await route.fulfill({ path: isAsset ? file : path.join(dist, 'index.html') });
  });
}

const maskImage = (locator: Locator) =>
  locator.evaluate((el) => {
    const style = getComputedStyle(el);
    return style.maskImage || style.getPropertyValue('-webkit-mask-image');
  });

// Exercise the real build with deployment settings present in its inherited
// environment as well as the default. Neither may change this root-web-app test.
const buildEnvironments: Record<string, NodeJS.ProcessEnv> = {
  default: {},
  'sub-path': { VITE_BASE_PATH: '/chat/' },
  extension: { VITE_EXTENSION_BUILD: '1' },
};

for (const [name, inheritedEnv] of Object.entries(buildEnvironments)) {
  test.describe(name, () => {
    let dist: string;
    // Build here rather than in a webServer, so only runs that select these tests
    // pay for it and they never pick up a stale bundle. One build per environment.
    test.describe.configure({ mode: 'default' });
    test.beforeAll(() => {
      test.setTimeout(180_000);
      const { config, workerIndex } = test.info();
      const webui = path.dirname(config.configFile!);
      dist = path.join(webui, 'node_modules/.cache', `dist-rtl-${name}-${workerIndex}`);
      execFileSync('npx', ['vite', 'build', '--outDir', dist, '--emptyOutDir'], {
        cwd: webui,
        // This fixture serves a root-mounted web app, not an extension panel.
        env: { ...process.env, ...inheritedEnv, VITE_BASE_PATH: '/', VITE_EXTENSION_BUILD: '0' },
        stdio: ['ignore', 'ignore', 'inherit'],
      });
    });

    test('@dev-only the built app lays out right-to-left tables and titles', async ({ page }) => {
      await serveBuiltApp(page, dist);
      await page.goto(`${origin}/chat/${id}`);

      const message = page.locator('.chat-message').filter({ hasText: 'افتح الملف' });
      const paragraph = message.locator('p', { hasText: 'افتح الملف' });
      await expect(paragraph).toBeVisible();
      const table = message.locator('table');
      expect(await table.evaluate((el) => el.matches(':dir(rtl)'))).toBe(true);
      // A narrow right-to-left table ends where the right-to-left paragraph does.
      const tableBox = (await table.boundingBox())!;
      const paragraphBox = (await paragraph.boundingBox())!;
      expect(tableBox.width).toBeLessThan(paragraphBox.width / 2);
      expect(tableBox.x + tableBox.width).toBeCloseTo(paragraphBox.x + paragraphBox.width, 0);

      // A long title fades at its end, which is on the left in a right-to-left one.
      const rightToLeft = page.getByTestId('conversation-title').filter({ hasText: title });
      const leftToRight = page.getByTestId('conversation-title').filter({ hasText: 'milk, bread' });
      await expect(rightToLeft).toBeVisible();
      await expect(leftToRight).toBeVisible();
      expect(await maskImage(leftToRight)).toMatch(/linear-gradient\((to right|90deg),/);
      expect(await maskImage(rightToLeft)).toMatch(/linear-gradient\((to left|270deg),/);
    });
  });
}
