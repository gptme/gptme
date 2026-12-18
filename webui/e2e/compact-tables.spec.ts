import { test, expect } from '@playwright/test';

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

test('markdown tables are compact, wrap naturally and overflow locally', async ({
  page,
}, testInfo) => {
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
