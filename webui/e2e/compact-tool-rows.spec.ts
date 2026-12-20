import { test, expect } from '@playwright/test';

const ts = (n: number) => `2026-01-01T00:00:${String(n).padStart(2, '0')}Z`;
const out = (n: number) => Array.from({ length: n }, (_, i) => `line ${i + 1}`).join('\n');

const log = [
  { role: 'user', content: 'Inspect this turn.', timestamp: ts(0) },
  {
    role: 'assistant',
    content:
      'First I will list files.\n\n@shell(call_a): {"command": "ls -la"}\n\nand count them\n\n@shell(call_b): {"command": "ls | wc -l"}',
    timestamp: ts(1),
  },
  {
    role: 'system',
    content: `Ran command: \`ls -la\`\n\n\`\`\`stdout\n${out(6)}\n\`\`\``,
    call_id: 'call_a',
    timestamp: ts(2),
  },
  {
    role: 'system',
    content: 'Ran command: `ls | wc -l`\n\n```stdout\n6\n```',
    call_id: 'call_b',
    timestamp: ts(3),
  },
  {
    role: 'assistant',
    content: '@shell(call_d): {"command": "echo d"}',
    timestamp: ts(4),
  },
  {
    role: 'system',
    content: 'Ran command: `echo d`\n\n```stdout\nd\n```',
    call_id: 'call_d',
    timestamp: ts(5),
  },
  {
    role: 'assistant',
    content: '@shell(call_e): {"command": "echo e"}',
    timestamp: ts(6),
  },
  {
    role: 'system',
    content: 'Ran command: `echo e`\n\n```stdout\ne\n```',
    call_id: 'call_e',
    timestamp: ts(7),
  },
  {
    role: 'assistant',
    content: '@read(call_c): {"path": "missing.txt"}',
    timestamp: ts(4),
  },
  {
    role: 'system',
    content: 'Ran command: `read missing.txt`\n\n```stderr\ncat: missing.txt: No such file\n```',
    call_id: 'call_c',
    metadata: { tool: 'read', tool_status: 'failed' },
    timestamp: ts(5),
  },
  // A legacy result with nothing to pair on keeps its full card.
  { role: 'assistant', content: '```shell\npwd\n```', timestamp: ts(6) },
  { role: 'system', content: 'Ran command: LEGACY-UNPAIRED-RESULT', timestamp: ts(7) },
  { role: 'assistant', content: 'FINAL REPLY: done.', timestamp: ts(8) },
];

for (const width of [1280, 390]) {
  test(`tool results pair with their call behind one row (${width}px)`, async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.goto('/?demo=1');
    await page.getByText('Introduction to gptme').first().click();
    await expect(page.locator('[data-message-index]').first()).toBeVisible();
    await page.evaluate(async (fixture) => {
      const { replaceLog } = await import('/src/stores/conversations.ts');
      replaceLog('introduction', fixture);
    }, log);
    await page.setViewportSize({ width, height: 900 });
    if (width < 768) {
      // Crossing the breakpoint remounts the demo loader; install the fixture again.
      await expect
        .poll(() =>
          page.evaluate(async () => {
            const { conversations$ } = await import('/src/stores/conversations.ts');
            return conversations$.get('introduction').data.log.peek()?.length;
          })
        )
        .toBeGreaterThan(0);
      await page.evaluate(async (fixture) => {
        const { replaceLog } = await import('/src/stores/conversations.ts');
        replaceLog('introduction', fixture);
      }, log);
    }
    await page
      .getByRole('button', { name: /steps?/ })
      .first()
      .click();
    const panel = page.getByTestId('step-panel');
    await expect(panel).toBeVisible();

    const rows = panel.locator('[data-tool-result-row]');
    await expect(rows).toHaveCount(5);
    await expect(rows.nth(0)).toContainText('ls -la');
    await expect(rows.nth(0)).toContainText('6 lines');
    await expect(rows.nth(1)).toContainText('ls | wc -l');
    await expect(rows.nth(1)).toContainText('1 line');

    // Output stays behind the row until asked for; the row is the only trace.
    await expect(rows.nth(0).getByText('Ran command')).toBeHidden();
    await rows.nth(0).locator('summary').first().click();
    await expect(rows.nth(0).getByText('Ran command')).toBeVisible();

    // A failed call stays open, and says so.
    await expect(rows.nth(4)).toHaveAttribute('open', '');
    await expect(rows.nth(4)).toContainText('failed');

    // Two consecutive shell calls with nothing between them fold into one run.
    // The call that has prose around it, and the failed read, stay outside it.
    const run = panel.locator('[data-tool-run="shell"]');
    await expect(run).toHaveCount(1);
    await expect(run.locator('summary').first()).toContainText('×2');
    await expect(run).not.toHaveAttribute('open', '');
    await expect(run.locator('[data-tool-result-row]')).toHaveCount(2);
    await expect(run.locator('[data-tool-result-row]').first()).toBeHidden();
    await run.locator('summary').first().click();
    await expect(run.locator('[data-tool-result-row]').first()).toBeVisible();
    await expect(run.locator('[data-tool-result-row]').nth(1)).toContainText('echo e');

    // The result nothing can pair with is not hidden or relabelled.
    await expect(panel.getByText('LEGACY-UNPAIRED-RESULT')).toBeVisible();
    await expect(panel.getByText('FINAL REPLY: done.')).toBeVisible();

    const overflow = await panel
      .getByTestId('turn-details-scroll')
      .evaluate((el) => el.scrollWidth - el.clientWidth);
    expect(overflow).toBeLessThanOrEqual(1);
  });
}

test('an expanded turn in the transcript uses the same result rows', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto('/?demo=1');
  await page.getByText('Introduction to gptme').first().click();
  await expect(page.locator('[data-message-index]').first()).toBeVisible();
  await page.evaluate(async (fixture) => {
    const { replaceLog } = await import('/src/stores/conversations.ts');
    replaceLog('introduction', fixture);
  }, log);
  // Shift keeps the turn inline instead of sending it to the side panel.
  await page
    .getByRole('button', { name: /steps?/ })
    .first()
    .click({ modifiers: ['Shift'] });
  const rows = page.locator('[data-message-index] [data-tool-result-row]');
  await expect(rows).toHaveCount(5);
  await expect(rows.nth(0)).toContainText('ls -la');
  await expect(rows.nth(0)).toContainText('6 lines');
  await expect(page.getByText('LEGACY-UNPAIRED-RESULT')).toBeVisible();
});
