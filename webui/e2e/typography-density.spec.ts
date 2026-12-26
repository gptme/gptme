import { test, expect, type Page } from '@playwright/test';

const conversationId = 'introduction';

const sample = [
  '# Heading one',
  '',
  'A paragraph of assistant prose so we can measure the body type scale.',
  '',
  '## Heading two',
  '',
  'More body copy under the second heading.',
  '',
  '### Heading three',
  '',
  '#### Heading four',
  '',
  '##### Heading five',
  '',
  '- first bullet',
  '- second bullet',
  '',
  '> a quoted line',
].join('\n');

async function loadSample(page: Page, theme: 'light' | 'dark') {
  await page.addInitScript((value) => {
    localStorage.setItem('theme', value);
    document.documentElement.classList.toggle('dark', value === 'dark');
    document.documentElement.style.colorScheme = value;
  }, theme);
  await page.setViewportSize({ width: 1280, height: 860 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').first().click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(
    async ({ id, content }) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog(id, [
        { role: 'user', content: 'Show me headings.', timestamp: '2026-01-01T00:00:00Z' },
        { role: 'assistant', content, timestamp: '2026-01-01T00:00:01Z' },
      ]);
    },
    { id: conversationId, content: sample }
  );
  await expect(page.locator('[data-message-index="1"] h1')).toHaveText('Heading one');
}

function px(value: string): number {
  return parseFloat(value);
}

test('type scale is chrome 13px, body 15px, headings without boxed borders', async ({
  page,
}, testInfo) => {
  await loadSample(page, 'light');

  // The open conversation's title also appears in the top bar, so scope to the sidebar row.
  const navTitle = page.getByTestId('conversation-list').getByText('Introduction to gptme').first();
  const titleSize = px(await navTitle.evaluate((el) => getComputedStyle(el).fontSize));
  expect(titleSize).toBeGreaterThanOrEqual(12.5);
  expect(titleSize).toBeLessThan(14);

  const barTitle = page.getByTestId('conversation-title-bar-name');
  const barTitleSize = px(await barTitle.evaluate((el) => getComputedStyle(el).fontSize));
  expect(barTitleSize).toBeGreaterThanOrEqual(12.5);
  expect(barTitleSize).toBeLessThan(14);

  const paragraph = page.locator('[data-message-index="1"] .chat-message > p').first();
  const body = await paragraph.evaluate((el) => {
    const s = getComputedStyle(el);
    return { fontSize: s.fontSize, lineHeight: s.lineHeight };
  });
  expect(px(body.fontSize)).toBeGreaterThanOrEqual(14.5);
  expect(px(body.fontSize)).toBeLessThanOrEqual(16);
  expect(px(body.lineHeight) / px(body.fontSize)).toBeGreaterThanOrEqual(1.55);

  // Lists and quotes use the same message scale as prose (no mid-reply size change).
  for (const sel of ['li', 'blockquote']) {
    const el = page.locator(`[data-message-index="1"] .chat-message ${sel}`).first();
    const size = px(await el.evaluate((e) => getComputedStyle(e).fontSize));
    expect(size).toBeCloseTo(px(body.fontSize), 1);
  }

  // Headings never drop below the body size (h4/h5 stay a step above or equal, heavier).
  for (const tag of ['h3', 'h4', 'h5']) {
    const h = page.locator(`[data-message-index="1"] ${tag}`).first();
    const size = px(await h.evaluate((e) => getComputedStyle(e).fontSize));
    expect(size, tag).toBeGreaterThanOrEqual(px(body.fontSize));
  }

  const heading = page.locator('[data-message-index="1"] h1');
  const headingStyle = await heading.evaluate((el) => {
    const s = getComputedStyle(el);
    return {
      fontSize: s.fontSize,
      fontWeight: s.fontWeight,
      borderBottomWidth: s.borderBottomWidth,
    };
  });
  expect(px(headingStyle.fontSize)).toBeGreaterThanOrEqual(18);
  expect(px(headingStyle.fontSize)).toBeLessThanOrEqual(22);
  expect(Number(headingStyle.fontWeight)).toBeLessThanOrEqual(600);
  expect(headingStyle.borderBottomWidth).toBe('0px');

  const chrome = await page.evaluate(() => getComputedStyle(document.body).fontSize);
  expect(px(chrome)).toBeGreaterThanOrEqual(12.5);
  expect(px(chrome)).toBeLessThan(14);

  const row = navTitle.locator('xpath=ancestor::*[contains(@class,"cursor-pointer")][1]');
  const rowBox = await row.boundingBox();
  expect(rowBox?.height).toBeTruthy();
  expect(rowBox!.height).toBeLessThan(72);

  await page.screenshot({ path: testInfo.outputPath('typography-light.png') });
});

test('dark theme keeps the same type scale and heading contrast', async ({ page }, testInfo) => {
  await loadSample(page, 'dark');
  await expect(page.locator('html')).toHaveClass(/dark/);

  const paragraph = page.locator('[data-message-index="1"] .chat-message > p').first();
  const bodySize = px(await paragraph.evaluate((el) => getComputedStyle(el).fontSize));
  expect(bodySize).toBeGreaterThanOrEqual(14.5);
  expect(bodySize).toBeLessThanOrEqual(16);

  const heading = page.locator('[data-message-index="1"] h1');
  const headingStyle = await heading.evaluate((el) => {
    const s = getComputedStyle(el);
    return { borderBottomWidth: s.borderBottomWidth, color: s.color };
  });
  expect(headingStyle.borderBottomWidth).toBe('0px');
  expect(headingStyle.color).not.toBe('rgba(0, 0, 0, 0)');

  await page.screenshot({ path: testInfo.outputPath('typography-dark.png') });
});
