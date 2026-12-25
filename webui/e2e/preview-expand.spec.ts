import { test, expect, type Page } from '@playwright/test';

// The inline Preview tab offers Expand only when the rendered document is taller
// than the cap. These are the ways it can get there (or stop being there) after
// the tab is already open (gptme/gptme#6645). jsdom has no layout, so only a
// real browser can decide them.

const conversationId = 'introduction';
const remoteImage = 'https://images.example.test/tall.svg';
const tallSvg =
  '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="1200"><rect width="200" height="1200" fill="teal"/></svg>';

// Under the cap on a wide column, well over it on a narrow one.
const wrapping = Array.from(
  { length: 5 },
  (_, i) => `Paragraph ${i + 1}: ${'words that wrap onto more lines in a narrow column '.repeat(3)}`
).join('\n\n');

async function openPreview(page: Page, markdown: string, lang = 'markdown') {
  // Address the conversation directly: narrow layouts start with the list closed.
  await page.goto(`/chat/${conversationId}?demo=1`);
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(
    async ({ id, content }) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog(id, [
        { role: 'user', content: 'Show me a document.', timestamp: '2026-01-01T00:00:00Z' },
        { role: 'assistant', content, timestamp: '2026-01-01T00:00:01Z' },
      ]);
    },
    { id: conversationId, content: `\`\`\`${lang}\n${markdown}\n\`\`\`\n` }
  );
  const message = page.locator('[data-message-index="1"]');
  // A save block sits in a collapsed tool block. A plain click would send it to
  // the side panel; Shift keeps the inline disclosure.
  const summary = message.locator('details.tool-block > summary');
  if (lang !== 'markdown') await summary.click({ modifiers: ['Shift'] });
  await message.getByRole('tab', { name: /preview/i }).click();
  const preview = message.locator('.preview-content');
  await expect(preview).toBeVisible();
  return { message, preview, summary };
}

const hiddenHeight = (el: Element) => el.scrollHeight - el.clientHeight;

async function expectExpandLiftsCap(page: Page) {
  const message = page.locator('[data-message-index="1"]');
  const preview = message.locator('.preview-content');
  await message.getByRole('button', { name: 'Expand' }).click();
  await expect.poll(() => preview.evaluate(hiddenHeight)).toBeLessThanOrEqual(1);
  await expect(preview).toHaveCSS('max-height', 'none');
  await expect(message.getByRole('button', { name: 'Collapse' })).toBeVisible();
}

for (const viewport of [
  { name: 'desktop', width: 1280, height: 800 },
  { name: 'mobile', width: 390, height: 800 },
]) {
  test.describe(`inline preview Expand, ${viewport.name}`, () => {
    test.use({ viewport: { width: viewport.width, height: viewport.height } });

    test('appears when a remote image loads', async ({ page }) => {
      await page.route(remoteImage, (route) =>
        route.fulfill({ contentType: 'image/svg+xml', body: tallSvg })
      );
      const { message } = await openPreview(page, `# Shot\n\n![tall](${remoteImage})`);
      await expect(message.getByRole('button', { name: 'Expand' })).toHaveCount(0);

      await message.getByRole('button', { name: /load remote image/i }).click();

      await expectExpandLiftsCap(page);
    });

    test('appears when nested content opens, and goes when it closes', async ({ page }) => {
      // A <thinking> block is the collapsible the preview renderer emits. Keep the
      // source under the length heuristic, and the cap low enough to overflow it.
      await page.setViewportSize({ width: viewport.width, height: 600 });
      const thought = Array.from({ length: 16 }, (_, i) => `thought ${i + 1}`).join('\n');
      const { message, preview } = await openPreview(
        page,
        `# Notes\n\n<thinking>\n${thought}\n</thinking>\n\nShort.`
      );
      const summary = preview.locator('details > summary');
      await expect(summary).toBeVisible();
      await expect(message.getByRole('button', { name: 'Expand' })).toHaveCount(0);

      await summary.click();
      await expect(message.getByRole('button', { name: 'Expand' })).toBeVisible();

      await summary.click();
      await expect(message.getByRole('button', { name: 'Expand' })).toHaveCount(0);

      await summary.click();
      await expectExpandLiftsCap(page);
    });

    test('appears when the column narrows without a window resize', async ({ page }) => {
      const { message, preview } = await openPreview(page, wrapping);
      // Resizing the message stands in for a side panel taking column width.
      // Start wide so the document fits under the cap on both layouts.
      await message.evaluate((el) => ((el as HTMLElement).style.width = '1000px'));
      await expect(message.getByRole('button', { name: 'Expand' })).toHaveCount(0);
      await expect.poll(() => preview.evaluate(hiddenHeight)).toBeLessThanOrEqual(1);

      await message.evaluate((el) => ((el as HTMLElement).style.width = '220px'));

      await expectExpandLiftsCap(page);
    });

    const headings = Array.from({ length: 12 }, (_, i) => `## Heading ${i + 1}`).join('\n\n');
    const resize = async (page: Page) => {
      await page.setViewportSize({ width: viewport.width - 10, height: viewport.height - 10 });
      // Let the resize be delivered while the preview is still hidden.
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 50))));
    };

    // Browsers still lay out a closed <details>, so this one guards the path
    // rather than reproducing a failure; display:none below is the case that
    // reports zero sizes.
    test('survives a window resize while the tool block is closed', async ({ page }) => {
      const { message, summary } = await openPreview(page, headings, 'save notes.md');
      await expect(message.getByRole('button', { name: 'Expand' })).toBeVisible();

      await summary.click();
      await resize(page);
      await summary.click({ modifiers: ['Shift'] });

      await expectExpandLiftsCap(page);
    });

    test('survives a window resize while an ancestor is not displayed', async ({ page }) => {
      const { message } = await openPreview(page, headings);
      await expect(message.getByRole('button', { name: 'Expand' })).toBeVisible();

      await message.evaluate((el) => ((el as HTMLElement).style.display = 'none'));
      await resize(page);
      await message.evaluate((el) => ((el as HTMLElement).style.display = ''));

      await expectExpandLiftsCap(page);
    });
  });
}
