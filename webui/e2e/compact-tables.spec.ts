import { test, expect, type Page } from '@playwright/test';

const conversationId = 'introduction';

const narrow = [
  '| Tool | Use |',
  '| --- | --- |',
  '| shell | Run commands |',
  '| save | Write files |',
].join('\n');
const longCell =
  'A cell with enough prose that it must wrap inside the message instead of stretching the table past the reading column';
const wrapping = ['| Field | Notes |', '| --- | --- |', `| notes | ${longCell} |`].join('\n');
const wideHeader = Array.from({ length: 14 }, (_, i) => `column_${i}_identifier`);
const wide = [
  `| ${wideHeader.join(' | ')} |`,
  `| ${wideHeader.map(() => '---').join(' | ')} |`,
  `| ${wideHeader.map((h) => `${h}_value`).join(' | ')} |`,
].join('\n');

async function loadCompactTables(page: Page) {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').first().click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(
    async ({ id, content }) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog(id, [
        { role: 'user', content: 'Show me tables.', timestamp: '2026-01-01T00:00:00Z' },
        { role: 'assistant', content, timestamp: '2026-01-01T00:00:01Z' },
      ]);
    },
    {
      id: conversationId,
      content: `Narrow:\n\n${narrow}\n\nWrapping:\n\n${wrapping}\n\nWide:\n\n${wide}\n`,
    }
  );
  const tables = page.locator('[data-message-index="1"] table');
  await expect(tables).toHaveCount(3);
  return tables;
}

test('markdown tables are compact, wrap naturally and overflow locally', async ({
  page,
}, testInfo) => {
  const tables = await loadCompactTables(page);
  const [narrowTable, wrapTable, wideTable] = [tables.nth(0), tables.nth(1), tables.nth(2)];

  // No grid or card: cells carry only horizontal separators, the table no frame.
  const style = await narrowTable.evaluate((table) => {
    const td = getComputedStyle(table.querySelector('td')!);
    const th = getComputedStyle(table.querySelector('th')!);
    const t = getComputedStyle(table);
    return {
      tdLeft: td.borderLeftWidth,
      tdRight: td.borderRightWidth,
      thBottom: th.borderBottomWidth,
      tableTop: t.borderTopWidth,
      radius: t.borderTopLeftRadius,
    };
  });
  expect(style).toEqual({
    tdLeft: '0px',
    tdRight: '0px',
    thBottom: '1px',
    tableTop: '0px',
    radius: '0px',
  });

  // A narrow table keeps its natural width instead of stretching to the column.
  const message = page.locator('[data-message-index="1"]');
  const messageWidth = (await message.boundingBox())!.width;
  expect((await narrowTable.boundingBox())!.width).toBeLessThan(messageWidth / 2);

  // Long prose wraps inside the column: the table fits and does not scroll.
  const wrapMetrics = await wrapTable.evaluate((t) => ({
    scroll: t.scrollWidth,
    client: t.clientWidth,
    rowHeight: t.querySelector('tbody tr')!.getBoundingClientRect().height,
  }));
  expect(wrapMetrics.scroll).toBeLessThanOrEqual(wrapMetrics.client + 1);
  // One-line body cells are ~30px (13px * 1.375 leading + py-1.5). A wrap is
  // ~48px, so 40 sits between a false one-line pass and a real two-line row.
  expect(wrapMetrics.rowHeight).toBeGreaterThan(40);

  // A table that can't fit scrolls on its own; the chat never scrolls sideways.
  const wideMetrics = await wideTable.evaluate((t) => ({
    scroll: t.scrollWidth,
    client: t.clientWidth,
    overflowX: getComputedStyle(t).overflowX,
  }));
  expect(wideMetrics.overflowX).toBe('auto');
  expect(wideMetrics.scroll).toBeGreaterThan(wideMetrics.client);
  const viewport = page.getByTestId('message-scroll-viewport');
  const chat = await viewport.evaluate((v) => ({ scroll: v.scrollWidth, client: v.clientWidth }));
  expect(chat.scroll).toBeLessThanOrEqual(chat.client + 1);

  await message.screenshot({ path: testInfo.outputPath('compact-tables.png') });
});

test('dark-mode row separators stay visible against the page', async ({ page }, testInfo) => {
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'));
  const tables = await loadCompactTables(page);
  await expect(page.locator('html')).toHaveClass(/dark/);

  const contrast = await tables.nth(0).evaluate((table) => {
    const parse = (color: string) => {
      const n = color.match(/[\d.]+/g)!.map(Number);
      return { r: n[0], g: n[1], b: n[2], a: n.length > 3 ? n[3] : 1 };
    };
    const luminance = (r: number, g: number, b: number) => {
      const lin = [r, g, b].map((n) => {
        const s = n / 255;
        return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
      });
      return lin[0] * 0.2126 + lin[1] * 0.7152 + lin[2] * 0.0722;
    };
    const td = table.querySelector('td')!;
    const border = parse(getComputedStyle(td).borderBottomColor);
    let surface: Element | null = td;
    let background = parse('rgba(0, 0, 0, 0)');
    while (surface && background.a === 0) {
      background = parse(getComputedStyle(surface).backgroundColor);
      surface = surface.parentElement;
    }
    const composited = {
      r: border.r * border.a + background.r * (1 - border.a),
      g: border.g * border.a + background.g * (1 - border.a),
      b: border.b * border.a + background.b * (1 - border.a),
    };
    const a = luminance(composited.r, composited.g, composited.b);
    const b = luminance(background.r, background.g, background.b);
    return {
      border: getComputedStyle(td).borderBottomColor,
      background: `rgb(${background.r}, ${background.g}, ${background.b})`,
      contrast: (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05),
    };
  });
  await page
    .locator('[data-message-index="1"]')
    .screenshot({ path: testInfo.outputPath('compact-tables-dark.png') });

  // border-border/60 on .dark composites to ~1.08 against --background (8%).
  // 1.4 is the floor that CSS fails and foreground/15 passes.
  expect(contrast.contrast, JSON.stringify(contrast)).toBeGreaterThanOrEqual(1.4);
});
